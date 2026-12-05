"""Project complete saved sequence-head results through explicit public fields.

This program performs no training, prediction, audio decode or model import.
Private row metadata is read only to recompute whole-cohort aggregates. Nothing
is copied recursively from private JSON to the public result.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


CLASSES = ("MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z",
           "HEY", "PARTIAL_M", "PARTIAL_V", "OPEN_HEY", "OPEN_PLAIN")
NAMES = CLASSES[:8]
DECISIONS = NAMES + ("OTHER",)
OUTCOMES = ("correct_named_acceptance", "wrong_named_acceptance", "rejected_named_row", "rejected_control")
ENGINES = {"coqui-fastpitch-vctk-hifigan-v2": "FastPitch",
           "paddlespeech-fastspeech2-vctk-pwgan": "Paddle"}
SPLIT_NAMES = tuple(f"person-{i:02d}" for i in range(1, 7)) + (
    "engine-fastpitch", "engine-paddle", "full1053-r40")
KINDS = ("parent",) * 6 + ("engine_and_parent", "engine_and_parent", "opened_report_only")
TRAIN_COUNTS = (1029,) * 6 + (537, 725, 1053)
TEST_COUNTS = (24,) * 6 + (72, 72, 72)
CHECKS = ("each_name_at_least_10_of_12", "each_engine_name_at_least_4_of_6",
          "own_support_each_nondecreasing", "controls_nondecreasing",
          "wrong_names_decrease", "zero_target_false_accepts")
VOCABULARY = "d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0"
SCALAR_COUNTS = ("rows", "named_rows", "own_total", "named_rejected", "controls",
                 "controls_rejected", "wrong_named_acceptances")
KNOWN_MESSAGES = frozenset((
    "CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL",
    "CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH",
    "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT",
    "STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
    "FUNCTION_EVALUATION_LIMIT_REACHED", "ABNORMAL_TERMINATION_IN_LNSRCH", "ABNORMAL: ",
))


def need(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            need(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def sha(value):
    need(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "EXACT_SHA256_REQUIRED")
    return value


def integer(value, minimum=0):
    need(type(value) is int and value >= minimum, "NONNEGATIVE_INTEGER_REQUIRED")
    return value


def number(value):
    need(type(value) in (int, float) and math.isfinite(value), "FINITE_NUMBER_REQUIRED")
    return value


def boolean(value):
    need(type(value) is bool, "EXACT_BOOLEAN_REQUIRED")
    return value


def counts(row_results, output_key):
    """Independently reconstruct all accepted-label metrics from every row."""
    need(bool(row_results), "NONEMPTY_COMPLETE_COHORT_REQUIRED")
    truth = [r["truth"] for r in row_results]
    outputs = [r[output_key] for r in row_results]
    need(all(t in CLASSES for t in truth), "REGISTERED_TRUTH_CLASSES_REQUIRED")
    need(all(o["prediction"] in DECISIONS for o in outputs), "REGISTERED_DECISIONS_REQUIRED")
    raw_values = CLASSES if output_key == "candidate" else NAMES + ("OTHER",)
    need(all(o["raw"] in raw_values for o in outputs), "REGISTERED_RAW_CLASSES_REQUIRED")
    own = {c: sum(t == c and o["prediction"] == c for t, o in zip(truth, outputs)) for c in NAMES}
    named = sum(t in NAMES for t in truth)
    result = {"rows": len(truth), "named_rows": named,
        "own_supported": own, "own_denominators": {c: truth.count(c) for c in NAMES},
        "own_total": sum(own.values()),
        "named_rejected": sum(t in NAMES and o["prediction"] == "OTHER" for t, o in zip(truth, outputs)),
        "controls": len(truth) - named,
        "controls_rejected": sum(t not in NAMES and o["prediction"] == "OTHER" for t, o in zip(truth, outputs)),
        "wrong_named_acceptances": sum(o["prediction"] in NAMES and o["prediction"] != t for t, o in zip(truth, outputs)),
        "target_false_accepts": {c: sum(t != c and o["prediction"] == c for t, o in zip(truth, outputs)) for c in ("MERO", "VOSEN")},
        "target_non_target_denominators": {c: sum(t != c for t in truth) for c in ("MERO", "VOSEN")}}
    raw_named = sum(t in NAMES and o["raw"] == t for t, o in zip(truth, outputs))
    raw_all = sum(o["raw"] == t for t, o in zip(truth, outputs))
    if output_key == "candidate":
        result.update(raw_definition="class_argmax", raw_named_top1_correct=raw_named, raw_13_class_correct=raw_all)
    else:
        result.update(raw_definition="r35_family_readout", raw_family_readout_named_matches=raw_named,
                      raw_family_readout_label_matches=raw_all)
    return result


def public_counts(private, row_results, output_key, *, include_engines=True):
    expected = counts(row_results, output_key)
    need(all(private.get(k) == value for k, value in expected.items()), "SAVED_AGGREGATE_DIFFERS_FROM_COMPLETE_ROWS")
    public = {key: integer(private[key]) for key in SCALAR_COUNTS}
    for key in ("own_supported", "own_denominators"):
        public[key] = {c: integer(private[key][c]) for c in NAMES}
    for key in ("target_false_accepts", "target_non_target_denominators"):
        public[key] = {c: integer(private[key][c]) for c in ("MERO", "VOSEN")}
    raw_keys = ("raw_named_top1_correct", "raw_13_class_correct") if output_key == "candidate" else (
        "raw_family_readout_named_matches", "raw_family_readout_label_matches")
    public["raw_definition"] = "class_argmax" if output_key == "candidate" else "r35_family_readout"
    for key in raw_keys:
        public[key] = integer(private[key])
    confusion = Counter((r["truth"], r[output_key]["prediction"]) for r in row_results)
    public["accepted_confusion"] = {truth: {pred: confusion[truth, pred] for pred in DECISIONS} for truth in CLASSES}
    if include_engines:
        source_names = sorted({r["engine"] for r in row_results})
        need(all(name in ENGINES for name in source_names), "UNREGISTERED_PUBLIC_ENGINE")
        need(set(private["by_engine"]) == set(source_names), "COMPLETE_ENGINE_COVERAGE")
        public["by_engine"] = {
            ENGINES[name]: public_counts(private["by_engine"][name],
                [r for r in row_results if r["engine"] == name], output_key, include_engines=False)
            for name in source_names}
    return public


def public_fit(private, expected_samples):
    need(private["schema"] == "ordered-posterior-v1-fit", "FIT_SCHEMA")
    need(private["sample_count"] == expected_samples and private["weight_shape"] == [13, 5, 392], "FIT_GEOMETRY")
    need(private["numerical_failure"] is None and private["optimizer_failure"] is None and private["retry_count"] == 0 and
         private["heldout_checkpoint_selection"] is False, "NO_NUMERICAL_FAILURE_RETRY_OR_SELECTION")
    nfev = integer(private["nfev"], 1)
    nit = integer(private["nit"])
    completed = integer(private["completed_function_evaluations"], 1)
    need(nit <= 100 and nfev <= 150 and completed == nfev, "FIXED_COMPLETED_OPTIMIZER_BUDGET")
    need(private["l2"] == .001 and private["initialization"] == "zeros" and private["optimizer"] == "L-BFGS-B", "FIXED_OPTIMIZER")
    need(abs(number(private["sample_weight_sum"]) - 1.) <= 1e-12, "NORMALIZED_TRAINING_WEIGHTS")
    message = private["message"]
    need(type(message) is str, "OPTIMIZER_MESSAGE_TYPE")
    need(private["weight_constraint"] == "zero_feature_mean_per_class_state", "REGISTERED_WEIGHT_CONSTRAINT")
    result = {"converged": boolean(private["converged"]), "status": private["status"],
        "nit": nit, "nfev": nfev, "completed_function_evaluations": completed,
        "objective": number(private["objective"]), "gradient_l2_norm": number(private["gradient_l2_norm"]),
        "gradient_infinity_norm": number(private["gradient_infinity_norm"]),
        "sample_count": expected_samples, "frame_count": integer(private["frame_count"], 1),
        "parameter_array_shape": [13, 5, 392], "serialized_weight_values": 25480,
        "sample_weight_sum": number(private["sample_weight_sum"]), "l2": .001,
        "initialization": "zeros", "optimizer": "L-BFGS-B",
        "weight_constraint": "zero_feature_mean_per_class_state", "retry_count": 0,
        "heldout_checkpoint_selection": False, "numerical_failure_present": False,
        "message": message if message in KNOWN_MESSAGES else "UNRECOGNIZED_MESSAGE_RETAINED_PRIVATELY",
        "original_message_sha256": hashlib.sha256(message.encode()).hexdigest()}
    need(type(result["status"]) is int, "INTEGER_OPTIMIZER_STATUS")
    need(result["status"] in (0, 1) and result["converged"] is (result["status"] == 0),
         "CONSISTENT_CONVERGENCE_AND_OPTIMIZER_STATUS")
    return result


def progress_checks(candidate, baseline):
    need(candidate["rows"] == baseline["rows"] == 144 and
         candidate["own_denominators"] == baseline["own_denominators"] == dict.fromkeys(NAMES, 12), "OOF_FULL_DENOMINATORS")
    need(len(candidate["by_engine"]) == 2 and all(e["own_denominators"] == dict.fromkeys(NAMES, 6)
         for e in candidate["by_engine"].values()), "OOF_ENGINE_DENOMINATORS")
    return {
        "each_name_at_least_10_of_12": all(candidate["own_supported"][c] >= 10 for c in NAMES),
        "each_engine_name_at_least_4_of_6": all(e["own_supported"][c] >= 4 for e in candidate["by_engine"].values() for c in NAMES),
        "own_support_each_nondecreasing": all(candidate["own_supported"][c] >= baseline["own_supported"][c] for c in NAMES),
        "controls_nondecreasing": candidate["controls_rejected"] >= baseline["controls_rejected"],
        "wrong_names_decrease": candidate["wrong_named_acceptances"] < baseline["wrong_named_acceptances"],
        "zero_target_false_accepts": candidate["target_false_accepts"] == {"MERO": 0, "VOSEN": 0}}


def readout_diagnostic(rows):
    """The two algebraic tables explicitly preregistered in secondary scope."""
    def outcome(row, key):
        decision = row[key]["prediction"]
        if decision in NAMES:
            return "correct_named_acceptance" if decision == row["truth"] else "wrong_named_acceptance"
        return "rejected_named_row" if row["truth"] in NAMES else "rejected_control"
    joint = Counter((outcome(row, "baseline"), outcome(row, "candidate")) for row in rows)
    accepted = [row for row in rows if row["baseline"]["prediction"] in NAMES]
    agreement = Counter(("baseline_correct" if row["baseline"]["prediction"] == row["truth"] else "baseline_wrong",
                         "new_raw_agrees" if row["candidate"]["raw"] == row["baseline"]["prediction"] else "new_raw_differs")
                        for row in accepted)
    need(sum(joint.values()) == len(rows) and sum(agreement.values()) == len(accepted), "FULL_DIAGNOSTIC_DENOMINATORS")
    return {"rows": len(rows),
        "joint_fixed_decision_outcomes": {a: {b: joint[a, b] for b in OUTCOMES} for a in OUTCOMES},
        "baseline_accepted_rows": len(accepted), "baseline_rejected_rows": len(rows) - len(accepted),
        "baseline_accepted_correctness_by_new_raw_agreement": {
            a: {b: agreement[a, b] for b in ("new_raw_agrees", "new_raw_differs")}
            for a in ("baseline_correct", "baseline_wrong")},
        "truth_basis": "Original synthesis program intention, not independently verified acoustic truth.",
        "scope": "Already saved readout outcomes; no composite decision, new candidate, threshold search, fit or prediction."}


def project(plan_path, result_root, code_root, preregistration=None):
    plan_path, result_root, code_root = Path(plan_path), Path(result_root), Path(code_root)
    plan = read(plan_path)
    plan_sha = digest(plan_path)
    need(plan["schema"] == "kws-ordered-posterior-opened-development-v1" and plan["fits"] == 9,
         "DECLARED_NINE_FIT_PLAN")
    need(plan["classes"] == list(CLASSES) and plan["cuts"] == {"posterior_at_least": .5, "gap_strictly_above": .15}, "FIXED_CLASSES_AND_CUTS")
    need(plan["formal_G1"] is False and plan["product_qualification"] is False, "DEVELOPMENT_SCOPE")
    need(plan["feature_contract"]["vocabulary_sha256"] == VOCABULARY, "PINNED_INPUT_VOCABULARY")
    need(tuple(s["name"] for s in plan["splits"]) == SPLIT_NAMES and
         tuple(s["kind"] for s in plan["splits"]) == KINDS, "COMPLETE_FIXED_SPLIT_ORDER")
    snapshot_path = plan_path.parent / plan["snapshot"]["path"]
    need(digest(snapshot_path) == plan["snapshot"]["sha256"], "SNAPSHOT_DIGEST")
    snapshot = read(snapshot_path)
    rows = snapshot["rows"]
    need(len(rows) == 1125 and len({r["id"] for r in rows}) == 1125, "COMPLETE_INPUT_IDENTITIES")
    need([r["cohort"] for r in rows] == ["legacy"] * 909 + ["opened144"] * 144 + ["r40_report_only"] * 72,
         "ORDERED_INPUT_COHORTS")
    need(all(r["access_scope"] == "opened_development" for r in rows), "NO_PROTECTED_INPUT_ROWS")
    source_code = []
    need({x["name"] for x in plan["code"]} == {"ordered_posterior.py", "run_development.py"} and len(plan["code"]) == 2,
         "EXACT_EXECUTABLE_PINS")
    for entry in plan["code"]:
        code = code_root / entry["name"]
        need(digest(code) == entry["sha256"], "EXECUTABLE_SOURCE_DIGEST")
        source_code.append({"filename": entry["name"], "sha256": sha(entry["sha256"]), "bytes": code.stat().st_size})
    need(not (result_root / "FAILED.json").exists(), "STOPPED_RUN_CANNOT_PROJECT_AS_COMPLETE")
    started, complete, cold = (read(result_root / name) for name in ("STARTED.json", "COMPLETED.json", "COLD_REPLAY.json"))
    need(started["plan_sha256"] == plan_sha and started["planned_fits"] == complete["actual_fits"] == 9, "COMPLETE_BOUND_EXECUTION")
    need(len(complete["fits"]) == 9, "EXACT_NINE_RETURNED_FIT_RECORDS")
    need(cold["passed"] is True and cold["fits"] == 0 and cold["pid"] != started["pid"], "FRESH_COLD_REPLAY")
    need(tuple(r["split"] for r in cold["reports"]) == SPLIT_NAMES, "COMPLETE_COLD_COVERAGE")
    need(complete["automatic_promotion"] is False and complete["formal_G1"] is False and
         complete["product_qualification"] is False and complete["new_TTS_ASR_or_encoder_calls"] == 0, "SCOPE_PRESERVED")
    public_models, cohorts, oof, cold_aggregates, diagnostics = [], {}, {}, [], {}
    need("readout_complementarity" in plan["secondary"], "DIAGNOSTIC_REQUIRES_EXPLICIT_PREREGISTRATION")
    private_hashes = {"completed_sha256": digest(result_root / "COMPLETED.json"),
                      "cold_replay_sha256": digest(result_root / "COLD_REPLAY.json"), "split_return_sha256": []}
    for index, split in enumerate(plan["splits"]):
        need((len(split["train"]), len(split["test"])) == (TRAIN_COUNTS[index], TEST_COUNTS[index]), "EXACT_SPLIT_DENOMINATORS")
        folder = result_root / SPLIT_NAMES[index]
        returned = read(folder / "RETURNED.json")
        need(returned["split"] == SPLIT_NAMES[index] and returned["kind"] == KINDS[index], "RETURNED_SPLIT_IDENTITY")
        train_parents = {rows[i]["parent"] for i in split["train"]}
        test_parents = {rows[i]["parent"] for i in split["test"]}
        need(returned["training_parent_count"] == len(train_parents) and
             returned["test_parent_count"] == len(test_parents) and
             returned["parent_overlap"] == len(train_parents & test_parents) == 0,
             "SAVED_PARENT_COUNTS_MATCH_COMPLETE_SPLITS")
        binding = returned["model_binding"]
        need(binding["plan_sha256"] == plan_sha and binding["snapshot_sha256"] == digest(snapshot_path) and
             binding["class_order"] == list(CLASSES) and binding["cuts"] == plan["cuts"] and
             binding["input_vocabulary_sha256"] == VOCABULARY, "CHECKPOINT_INPUT_AND_DECISION_BINDING")
        for filename, field in (("model.npz", "model_sha256"), ("FIT_RETURNED.json", "fit_return_sha256"),
                                ("ROW_RESULTS.json", "row_results_sha256"), ("PREDICTIONS.npz", "predictions_sha256"),
                                ("TRAIN_WEIGHTS.npz", "train_weights_sha256")):
            need(digest(folder / filename) == returned[field], "SAVED_FIRST_RETURN_DIGEST")
        fit = read(folder / "FIT_RETURNED.json")
        need(fit == returned["fit"], "EXACT_FIT_RETURN_REPORT")
        need(complete["fits"][index] == {k: returned[k] for k in ("split", "kind", "model_sha256", "fit")}, "EXACT_COMPLETE_MODEL_INVENTORY")
        row_results = read(folder / "ROW_RESULTS.json")
        need(len(row_results) == TEST_COUNTS[index], "FULL_ROW_RESULT_DENOMINATOR")
        for position, row in zip(split["test"], row_results, strict=True):
            source = rows[position]
            need((row["id"], row["truth"], row["parent"], row["engine"]) ==
                 (source["id"], source["label"], source["parent"], source["engine"]), "SAVED_ROW_METADATA_BINDING")
            need(row["baseline"] == source["baseline"], "UNCHANGED_R35_BASELINE_RETURN")
            if index < 6:
                need(position not in oof, "DUPLICATE_OOF_ROW")
                oof[position] = row
        candidate = public_counts(returned["candidate"], row_results, "candidate")
        baseline = public_counts(returned["baseline"], row_results, "baseline")
        fit_public = public_fit(fit, TRAIN_COUNTS[index])
        public_models.append({"model_number": index + 1,
            "evaluation_role": "whole_person_fold" if index < 6 else "engine_and_person_transfer" if index < 8 else "full_fit_opened_R40_replay",
            "training_rows": TRAIN_COUNTS[index], "evaluation_rows": TEST_COUNTS[index],
            "training_parent_count": integer(returned["training_parent_count"], 1),
            "evaluation_parent_count": integer(returned["test_parent_count"], 1),
            "known_parent_overlap": integer(returned["parent_overlap"]),
            "model_sha256": sha(returned["model_sha256"]), "optimizer": fit_public})
        need(returned["parent_overlap"] == 0 and returned["formal_G1"] is False and
             returned["product_qualification"] is False and returned["new_neural_encoder_calls"] == 0, "RETURNED_SCOPE")
        if index >= 6:
            key = ("held_FastPitch", "held_Paddle", "opened_R40_72")[index - 6]
            cohorts[key] = {"scope": "opened_development_report_only", "candidate": candidate, "fixed_R35": baseline}
            diagnostics[key] = readout_diagnostic(row_results)
        replay = cold["reports"][index]
        pe, se = number(replay["max_probability_error"]), number(replay["max_score_error"])
        need(replay["rows"] == TEST_COUNTS[index] and 0 <= pe <= 1e-10 and 0 <= se <= 1e-10 and
             replay["decisions_equal"] is True, "COLD_FULL_ROW_AND_NUMERIC_CHECKS")
        cold_aggregates.append({"model_number": index + 1, "rows": TEST_COUNTS[index],
                                "max_normalized_score_error": pe, "max_sequence_score_error": se, "decisions_equal": True})
        private_hashes["split_return_sha256"].append({"model_number": index + 1, "sha256": digest(folder / "RETURNED.json")})
    need(sorted(oof) == list(range(909, 1053)), "ALL_144_OOF_ROWS_REQUIRED")
    primary_rows = [oof[i] for i in range(909, 1053)]
    candidate = public_counts(complete["oof144_candidate"], primary_rows, "candidate")
    baseline = public_counts(complete["oof144_baseline"], primary_rows, "baseline")
    checks = progress_checks(candidate, baseline)
    diagnostics["primary_OOF144"] = readout_diagnostic(primary_rows)
    need(complete["development_checks"] == checks and complete["development_progress"] == all(checks.values()), "DEVELOPMENT_DECISION_RECONSTRUCTION")
    prereg_public = {"status": "NOT_ATTACHED_BY_ROOT"}
    if preregistration is not None:
        need(preregistration["saved_before_first_fit"] is True and preregistration["plan_sha256"] == plan_sha, "PREREGISTRATION_LINKAGE")
        prereg_public = {"status": "ROOT_COMMITMENT_ATTACHED", "archive_sha256": sha(preregistration["archive_sha256"]),
                        "archive_bytes": integer(preregistration["archive_bytes"], 1),
                        "payload_files": integer(preregistration["payload_files"], 1),
                        "saved_before_first_fit": True, "plan_sha256": plan_sha}
    cold_invocation_history = {"additional_invocation_note_present": False}
    note_path = plan_path.parent / "COLD_PROCESS_NOTE.json"
    if note_path.exists():
        note = read(note_path)
        need(note["first_cold_attempt_exit"] == 1 and note["training_started"] == started and
             note["first_attempt_error"] == "fresh-process guard rejected reused PID before inputs/models were read",
             "COLD_INVOCATION_NOTE_BINDING")
        stderr = plan_path.parent / "cold.stderr.txt"
        need(stderr.is_file(), "ORIGINAL_COLD_GUARD_FAILURE_RETAINED")
        cold_invocation_history = {
            "additional_invocation_note_present": True,
            "initial_command_exit_code": 1,
            "initial_failure_stage": "PID guard, before reading input arrays or models",
            "initial_command_model_predictions": 0, "initial_command_fits": 0,
            "subsequent_action": "Unchanged preregistered cold code ran in an explicitly spawned child process.",
            "plan_source_models_and_metrics_changed": False,
            "original_error_preserved": True,
            "note_sha256": digest(note_path), "original_stderr_sha256": digest(stderr)}
    result = {
        "schema": "kws-ordered-posterior-public-development-v1",
        "status": "DEVELOPMENT_PROGRESS_CRITERIA_MET" if all(checks.values()) else "DEVELOPMENT_CRITERIA_NOT_MET",
        "scope": "Already opened synthetic development; no formal G1 or device acceptance.",
        "method": {"name": "Five-state full-sequence latent CRF on frozen phoneme posteriors",
            "input_dimensions": 392, "states_per_class": 5, "class_order": list(CLASSES),
            "all_valid_frames_consumed": True, "no_family_route": True,
            "weight_constraint": "zero_feature_mean_per_class_state", "l2": .001,
            "training_weights": "equal class mass then equal known-parent mass within class",
            "decision": {"named_class_must_be_unique_top": True, "normalized_score_at_least": .5,
                         "gap_strictly_above": .15, "scores_are_independently_calibrated_probabilities": False},
            "runtime_scope": "Host readout requiring a frozen Wav2Vec2 phoneme encoder; not standalone or SSC305-qualified."},
        "execution": {"actual_trained_heads": 9, "new_TTS_calls": 0, "new_ASR_calls": 0, "new_neural_encoder_calls": 0,
            "initial_head_prediction_rows": sum(TEST_COUNTS), "registered_cold_head_prediction_rows": sum(TEST_COUNTS),
            "count_scope": "Registered nine-fit execution and first successful cold replay only; later independent readbacks are accounted separately.",
            "additional_fits_for_public_projection": 0, "model_predictions_for_public_projection": 0,
            "automatic_retry": False, "optimizer_converged_heads": sum(m["optimizer"]["converged"] for m in public_models),
            "optimizer_not_converged_heads": sum(not m["optimizer"]["converged"] for m in public_models)},
        "primary_OOF144": {"candidate": candidate, "fixed_R35": baseline, "development_checks": checks,
                           "development_progress": all(checks.values())},
        "fixed_secondary_reports": cohorts, "trained_models": public_models,
        "preregistered_readout_diagnostics": diagnostics,
        "cold_replay": {"passed": True, "meaning": "Numerical reproducibility, not scientific or deployment qualification.",
                        "new_fits": 0, "models": cold_aggregates, "invocation_history": cold_invocation_history},
        "limits": {
            "raw_comparison": "Candidate raw is a 13-class argmax. R35 raw is its family/pair readout. Raw diagnostics have different definitions and are not ranked against each other.",
            "engine_reference": "R35 training included the held engines. Its saved accepted-label results are contextual references, not equally isolated transfer fits.",
            "source_truth": "Synthetic program intentions are labels. Frozen encoder posteriors and this head do not establish independent pronunciation truth.",
            "causal_claim": "The comparison changes representation, objective and training data. It does not isolate a single causal source of improvement.",
            "parent_identity": "Known canonical parent grouping; cross-corpus physical donor overlap remains unknown.",
            "R40_terminal_state": "CAL_SCIENTIFIC_REJECTED remains unchanged; its opened72 are report-only development and are never a reopened CAL or fresh BLIND.",
            "independent_confidence": "Cohort counts are not continuous-stream FAR or proof of physical SSC305 performance."},
        "evidence": {"plan_sha256": plan_sha, "snapshot_sha256": digest(snapshot_path),
            "input_vocabulary_sha256": VOCABULARY, "code": source_code,
            "original_inputs": {
                "ctc_archive_sha256": sha(plan["original_evidence"]["ctc_archive_sha256"]),
                "ctc_verified_payloads": integer(plan["original_evidence"]["ctc_verified_payloads"], 1),
                "r40_full_manifest_sha256": sha(plan["original_evidence"]["r40_full_manifest_sha256"]),
                "r40_restored_members": integer(plan["original_evidence"]["r40_restored_members"], 1)},
            "preregistration_archive": prereg_public, "saved_results": private_hashes},
        "formal_G1": False, "formal_G2": False, "training_authority": False,
        "product_qualification": False, "automatic_promotion": False,
        "public_boundary": "Only fixed methods, complete aggregates and hashes; no row/voice identities, transcripts, native programs, arrays, weights or private storage locations."}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--preregistration", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = project(args.plan, args.result, args.code_root,
                     None if args.preregistration is None else read(args.preregistration))
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "sha256": digest(args.output),
                      "actual_trained_heads": result["execution"]["actual_trained_heads"],
                      "new_fits_or_predictions_in_projection": 0}))


if __name__ == "__main__":
    main()
