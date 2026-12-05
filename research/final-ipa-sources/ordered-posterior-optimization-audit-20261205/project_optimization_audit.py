"""Public allowlist projection of a complete, cold-checked optimization audit.

Only saved files are read. This module never imports a classifier, calls an
objective, predicts a sequence, or reads audio. Saved score softmaxes and fixed
decisions are independently recomputed as algebraic integrity checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
from zoneinfo import ZoneInfo

import numpy as np

import project_ordered_results as prior


SCHEMA = "kws-ordered-posterior-optimization-audit-v1"
PUBLIC_SCHEMA = "kws-ordered-posterior-public-optimization-audit-v1"
CUTS = {"posterior_at_least": .5, "gap_strictly_above": .15}
METHOD = {
    "name": "ordered-posterior-v1-optimization-completion-audit",
    "initialization": "exact_saved_v1_weights_with_reset_lbfgs_history",
    "objective": "unchanged_original_Objective", "l2": .001,
    "class_count": 13, "state_count": 5, "batch_size": 32,
    "optimizer": "L-BFGS-B",
    "optimizer_options": {"maxiter": 1000, "maxfun": 1500, "maxcor": 10,
                          "maxls": 20, "ftol": 2.220446049250313e-9, "gtol": 1e-5},
    "max_actual_function_evaluations": 1500,
    "stationary_gradient_infinity_norm_at_most": 1e-5,
    "initial_return_match": {"rtol": 1e-8, "atol": 1e-10},
    "automatic_retries": 0, "heldout_checkpoint_selection": False,
    "new_neural_calls": 0,
}
ARTIFACTS = ("INITIAL_RETURN.npz", "TERMINAL_RETURN.npz", "EVALUATIONS.jsonl",
             "ACCEPTED_ITERATES.jsonl", "FIT_RETURNED.json", "model.npz")
SUMMARY_KEYS = ("objective", "gradient_l2_norm", "gradient_infinity_norm",
                "parameters_sha256", "gradient_sha256")
KNOWN_MESSAGES = prior.KNOWN_MESSAGES | {"ITERATION_LIMIT_REACHED"}
need, read, digest = prior.need, prior.read, prior.digest


def pin(root, entry):
    path = root / entry["path"]
    need(path.is_file() and not path.is_symlink() and digest(path) == prior.sha(entry["sha256"]),
         "PINNED_FILE_IDENTITY")
    return path


def array_sha(value):
    return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes(order="C")).hexdigest()


def model_values(path):
    """Read numerical weights without importing or executing a model."""
    with zipfile.ZipFile(path) as archive:
        need(sorted(archive.namelist()) == ["metadata.json", "weights.npy"], "EXACT_MODEL_MEMBERS")
        metadata = json.loads(archive.read("metadata.json"))
        payload = archive.read("weights.npy")
    weights = np.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)
    need(weights.dtype == np.float64 and weights.shape == (13, 5, 392) and
         np.isfinite(weights).all(), "FINITE_SAVED_MODEL_GEOMETRY")
    need(metadata["schema"] == "ordered-posterior-v1" and metadata["weight_shape"] == [13, 5, 392] and
         metadata["dtype"] == "float64" and metadata["weight_constraint"] == "zero_feature_mean_per_class_state" and
         metadata["weights_sha256"] == hashlib.sha256(payload).hexdigest(), "SAVED_MODEL_INTERNAL_IDENTITY")
    need(float(np.max(np.abs(weights.mean(axis=-1)))) <= 1e-12 * max(1., float(np.max(np.abs(weights)))),
         "SAVED_MODEL_FEATURE_CONSTRAINT")
    return weights


def binding(base_plan, base_sha, snapshot_sha, audit_sha=None):
    value = {"plan_sha256": base_sha, "snapshot_sha256": snapshot_sha,
             "class_order": list(prior.CLASSES), "cuts": CUTS,
             "input_vocabulary_sha256": prior.VOCABULARY}
    if audit_sha is not None:
        value.update(base_plan_sha256=base_sha, audit_plan_sha256=audit_sha)
    return value


def verify_binding(actual, expected):
    need(all(actual.get(k) == v for k, v in expected.items()), "FULL_INPUT_DECISION_MODEL_BINDING")


def validate_splits(rows, splits):
    need(len(rows) == 1125 and len({r["id"] for r in rows}) == 1125, "WHOLE_SNAPSHOT_REQUIRED")
    need([r["cohort"] for r in rows] == ["legacy"] * 909 + ["opened144"] * 144 +
         ["r40_report_only"] * 72, "ORIGINAL_COHORT_ORDER")
    need(all(r["access_scope"] == "opened_development" and r["label"] in prior.CLASSES for r in rows),
         "OPENED_INTENT_LABELS_ONLY")
    old = {r["parent"] for r in rows[:909]}
    opened = sorted({r["parent"] for r in rows[909:1053]})
    report = {r["parent"] for r in rows[1053:]}
    need((len(old), len(opened), len(report)) == (54, 6, 6) and old.isdisjoint(opened) and
         (old | set(opened)).isdisjoint(report), "WHOLE_CANONICAL_PARENT_COHORT_EXCLUSION")
    expected = []
    for index, parent in enumerate(opened):
        expected.append(dict(name=prior.SPLIT_NAMES[index], kind="parent",
            train=[i for i in range(1053) if rows[i]["parent"] != parent],
            test=[i for i in range(909, 1053) if rows[i]["parent"] == parent]))
    for index, engine in enumerate(prior.ENGINES, 6):
        test = [i for i in range(909, 1053) if rows[i]["engine"] == engine]
        excluded = {rows[i]["parent"] for i in test}
        expected.append(dict(name=prior.SPLIT_NAMES[index], kind="engine_and_parent",
            train=[i for i in range(1053) if rows[i]["engine"] != engine and rows[i]["parent"] not in excluded],
            test=test))
    expected.append(dict(name=prior.SPLIT_NAMES[-1], kind="opened_report_only",
                         train=list(range(1053)), test=list(range(1053, 1125))))
    need(splits == expected, "EXACT_ORIGINAL_NINE_SPLITS")
    for index, split in enumerate(splits):
        need((len(split["train"]), len(split["test"])) ==
             (prior.TRAIN_COUNTS[index], prior.TEST_COUNTS[index]), "FIXED_SPLIT_DENOMINATORS")
        need({rows[i]["parent"] for i in split["train"]}.isdisjoint(rows[i]["parent"] for i in split["test"]),
             "NO_TRAIN_EVALUATION_PARENT_OVERLAP")
        need({rows[i]["pcm_sha256"] for i in split["train"]}.isdisjoint(rows[i]["pcm_sha256"] for i in split["test"]),
             "NO_TRAIN_EVALUATION_PCM_OVERLAP")


def verify_weights(path, rows, train):
    selected = [rows[i] for i in train]
    cells = Counter((r["label"], r["parent"]) for r in selected)
    parents = {c: {r["parent"] for r in selected if r["label"] == c} for c in prior.CLASSES}
    need(all(parents.values()), "ALL_TRAINING_CLASSES_PRESENT")
    expected = np.array([1. / (13 * len(parents[r["label"]]) * cells[r["label"], r["parent"]])
                         for r in selected], dtype=np.float64)
    with np.load(path, allow_pickle=False) as saved:
        need(set(saved.files) == {"indices", "weights"} and saved["indices"].tolist() == train and
             saved["weights"].dtype == np.float64 and np.array_equal(saved["weights"], expected),
             "EXACT_ORIGINAL_CLASS_PARENT_WEIGHTS")


def saved_predictions(path, row_results, indices, rows):
    need(len(row_results) == len(indices), "COMPLETE_SAVED_ROW_COUNT")
    for index, row in zip(indices, row_results, strict=True):
        original = rows[index]
        need((row["id"], row["truth"], row["parent"], row["engine"]) ==
             (original["id"], original["label"], original["parent"], original["engine"]),
             "SAVED_ROW_SNAPSHOT_IDENTITY")
        need(row["baseline"] == original["baseline"], "FIXED_R35_SAME_ROW_RETURN")
    with np.load(path, allow_pickle=False) as saved:
        need(set(saved.files) == {"indices", "probabilities", "scores"} and
             saved["indices"].tolist() == indices, "EXACT_SAVED_PREDICTION_ORDER")
        probabilities, scores = saved["probabilities"], saved["scores"]
        need(probabilities.shape == scores.shape == (len(indices), 13) and
             probabilities.dtype == scores.dtype == np.float64 and
             np.isfinite(probabilities).all() and np.isfinite(scores).all(), "SAVED_PREDICTION_GEOMETRY")
        normalized = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        normalized /= normalized.sum(axis=1, keepdims=True)
        error = float(np.max(np.abs(normalized - probabilities)))
        need(error <= 1e-12 and np.all(probabilities >= 0) and
             np.allclose(probabilities.sum(axis=1), 1., atol=1e-12, rtol=0), "SAVED_SCORE_SOFTMAX_CONSISTENCY")
        for vector, row in zip(probabilities, row_results, strict=True):
            winner = int(np.argmax(vector))
            gap = float(vector[winner] - np.max(np.delete(vector, winner)))
            decision = prior.CLASSES[winner] if winner < 8 and vector[winner] >= .5 and gap > .15 else "OTHER"
            expected = {"raw": prior.CLASSES[winner], "prediction": decision,
                        "normalized_discriminant": float(vector[winner]), "gap": gap}
            need(all(row["candidate"].get(k) == v for k, v in expected.items()),
                 "SAVED_FIXED_DECISION_AND_SCALARS")
    return {"saved_rows_checked": len(indices), "maximum_saved_softmax_difference": error,
            "saved_decision_differences": 0, "new_classifier_predictions": 0}


def read_trace(path):
    def pairs(items):
        result = {}
        for key, value in items:
            need(key not in result, "DUPLICATE_TRACE_JSON_KEY")
            result[key] = value
        return result
    return [json.loads(line, object_pairs_hook=pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_TRACE_JSON")))
            for line in path.read_text().splitlines()]


def raw_return(path, recorded):
    with np.load(path, allow_pickle=False) as raw:
        need(set(raw.files) == {"parameters", "objective", "gradient"}, "EXACT_RAW_RETURN_MEMBERS")
        x, g, objective = raw["parameters"], raw["gradient"], raw["objective"]
        need(x.shape == g.shape == (25480,) and x.dtype == g.dtype == np.float64 and
             objective.shape == () and objective.dtype == np.float64 and
             np.isfinite(x).all() and np.isfinite(g).all(), "FINITE_RAW_RETURN_GEOMETRY")
        value = prior.number(float(objective))
        need(array_sha(x) == prior.sha(recorded["parameters_sha256"]) and
             array_sha(g) == prior.sha(recorded["gradient_sha256"]) and value == recorded["objective"],
             "RAW_RETURN_HASH_AND_OBJECTIVE_BINDING")
        need(math.isclose(float(np.linalg.norm(g)), prior.number(recorded["gradient_l2_norm"]),
                          rel_tol=1e-12, abs_tol=1e-14) and
             float(np.max(np.abs(g))) == recorded["gradient_infinity_norm"], "RAW_RETURN_GRADIENT_NORMS")
    return x, {key: (prior.sha(recorded[key]) if key.endswith("sha256") else prior.number(recorded[key]))
               for key in SUMMARY_KEYS}


def public_fit(folder, fit, original_fit, initial_values, expected_samples, expected_frames):
    need(fit["schema"] == SCHEMA + "-fit" and fit["method"] == METHOD, "EXACT_AUDIT_FIT_METHOD")
    need(fit["numerical_failure"] is None and fit["optimizer_failure"] is None and
         fit["retry_count"] == 0 and fit["heldout_rows_predicted"] == 0 and
         fit["new_neural_calls"] == 0 and fit["lbfgs_history_restored"] is False and
         fit["initialization"] == METHOD["initialization"], "FIT_SCOPE_AND_NO_RETRY")
    need(fit["sample_count"] == expected_samples and fit["frame_count"] == expected_frames and
         fit["weight_shape"] == [13, 5, 392] and abs(prior.number(fit["sample_weight_sum"]) - 1.) <= 1e-12,
         "ORIGINAL_TRAINING_GEOMETRY")
    nit, nfev = prior.integer(fit["nit"]), prior.integer(fit["nfev"], 1)
    need(nit <= 1000 and nfev <= 1500 and fit["completed_function_evaluations"] == nfev,
         "HARD_ACTUAL_OPTIMIZER_BUDGET")
    status = fit["status"]
    success, exhausted, stationary = (prior.boolean(fit[k]) for k in
                                      ("optimizer_success", "budget_exhausted", "stationary"))
    need(type(status) is int and status in (0, 1) and success is (status == 0) and
         exhausted is (status == 1), "CONSISTENT_OPTIMIZER_EXIT_FLAGS")
    evaluations, accepted = read_trace(folder / "EVALUATIONS.jsonl"), read_trace(folder / "ACCEPTED_ITERATES.jsonl")
    need(len(evaluations) == nfev and len(accepted) == nit + 1 and
         [e["nfev"] for e in evaluations] == list(range(1, nfev + 1)) and
         [a["nit"] for a in accepted] == list(range(nit + 1)), "COMPLETE_TRAINING_TRACE")
    for entry in evaluations:
        for key in SUMMARY_KEYS:
            prior.sha(entry[key]) if key.endswith("sha256") else prior.number(entry[key])
    for entry in accepted:
        position = prior.integer(entry["nfev"], 1)
        need(position <= nfev and all(entry[k] == evaluations[position - 1][k] for k in SUMMARY_KEYS),
             "ACCEPTED_ITERATE_BINDS_ORIGINAL_EVALUATION")
    need(all(fit["initial_return"][k] == accepted[0][k] and
             fit["terminal_return"][k] == accepted[-1][k] for k in SUMMARY_KEYS), "INITIAL_FINAL_TRACE_BINDING")
    initial, initial_summary = raw_return(folder / "INITIAL_RETURN.npz", fit["initial_return"])
    terminal, terminal_summary = raw_return(folder / "TERMINAL_RETURN.npz", fit["terminal_return"])
    need(np.array_equal(initial, initial_values.ravel()), "EXACT_ORIGINAL_WARM_START_PARAMETERS")
    centered = terminal.reshape(13, 5, 392)
    centered = centered - centered.mean(axis=-1, keepdims=True)
    need(np.array_equal(model_values(folder / "model.npz"), centered), "FINAL_MODEL_IS_FINAL_ACCEPTED_ITERATE")
    for key in ("objective", "gradient_l2_norm", "gradient_infinity_norm"):
        need(fit[key] == terminal_summary[key], "TOP_LEVEL_FINAL_SUMMARY")
        need(math.isclose(initial_summary[key], original_fit[key], rel_tol=1e-8, abs_tol=1e-10),
             "UNCHANGED_ORIGINAL_INITIAL_OBJECTIVE_AND_GRADIENT")
    decrease = initial_summary["objective"] - terminal_summary["objective"]
    need(prior.number(fit["objective_decrease"]) == decrease and
         stationary is (terminal_summary["gradient_infinity_norm"] <= 1e-5), "TRUTHFUL_DECREASE_AND_STATIONARITY")
    message = fit["message"]
    need(type(message) is str, "OPTIMIZER_MESSAGE_TYPE")
    return {"optimizer_success": success, "stationary": stationary, "budget_exhausted": exhausted,
            "status": status, "nit": nit, "nfev": nfev, "completed_function_evaluations": nfev,
            "initial": initial_summary, "terminal": terminal_summary, "objective_decrease": decrease,
            "training_rows": expected_samples, "training_frames": expected_frames,
            "training_weight_sum": prior.number(fit["sample_weight_sum"]),
            "message": message if message in KNOWN_MESSAGES else "UNRECOGNIZED_MESSAGE_RETAINED_PRIVATELY",
            "original_message_sha256": hashlib.sha256(message.encode()).hexdigest(),
            "initialization": "exact_saved_v1_weights_with_reset_lbfgs_history",
            "lbfgs_history_restored": False, "retry_count": 0, "heldout_checkpoint_selection": False,
            "training_evaluation_trace_rows": len(evaluations), "accepted_iterate_trace_rows": len(accepted),
            "training_evaluations_sha256": digest(folder / "EVALUATIONS.jsonl"),
            "accepted_iterates_sha256": digest(folder / "ACCEPTED_ITERATES.jsonl"),
            "initial_raw_return_sha256": digest(folder / "INITIAL_RETURN.npz"),
            "terminal_raw_return_sha256": digest(folder / "TERMINAL_RETURN.npz"),
            "elapsed_training_seconds": prior.number(fit["elapsed_seconds"])}


def comparison(current, initial, reference):
    keys = ("own_total", "named_rejected", "controls_rejected", "wrong_named_acceptances")
    return {"delta_from_initial_v1": {key: current[key] - initial[key] for key in keys},
            "delta_from_fixed_R35": {key: current[key] - reference[key] for key in keys},
            "meaning": "Algebraic differences on complete identical exposed rows; no checkpoint or threshold selection."}


def interpretation(all_stationary, development_progress):
    if all_stationary:
        optimization = "All nine terminal gradients meet the registered infinity-norm criterion; this does not prove a global optimum."
    else:
        optimization = "At least one terminal gradient does not meet the registered criterion; optimization sufficiency remains unestablished."
    development = ("The unchanged primary development checks pass." if development_progress else
                   "The unchanged primary development checks do not all pass.")
    return {"registered_gradient_criterion_met_for_all_models": all_stationary,
            "optimization": optimization, "development": development,
            "qualification": "These already exposed synthetic development rows do not establish pronunciation truth, fresh-source generalization, continuous FAR/FRR or device deployment."}


def project(plan_path, result_root, preregistration, previous_public_result):
    plan_path, result_root, previous_public_result = map(Path, (plan_path, result_root, previous_public_result))
    plan, plan_sha, root = read(plan_path), digest(plan_path), plan_path.parent
    need(plan["schema"] == SCHEMA and plan["method"] == METHOD and plan["fits"] == 9, "EXACT_NINE_FIT_AUDIT_PLAN")
    need(plan["parallel_workers"] == 3 and plan["maximum_seconds"] == 5400 and
         plan["maximum_seconds_per_fit"] == 4500 and plan["maximum_new_objective_evaluations"] == 13500 and
         plan["planned_final_prediction_rows"] == plan["planned_cold_prediction_rows"] == 360, "REGISTERED_AUDIT_BUDGETS")
    need(all(plan[k] is False for k in ("automatic_promotion", "formal_G1", "product_qualification",
                                     "protected_BLIND_or_G5_access")) and
         plan["new_TTS_ASR_or_encoder_calls"] == 0, "NON_ADMITTING_AUDIT_SCOPE")
    source = {e["name"]: pin(root, e) for e in plan["code"]}
    base_source = {e["name"]: pin(root, e) for e in plan["base_code"]}
    need(len(plan["code"]) == 2 and set(source) == {"optimization_audit.py", "run_optimization_audit.py"} and
         len(plan["base_code"]) == 2 and set(base_source) == {"ordered_posterior.py", "run_development.py"} and
         len({p.parent.resolve() for p in base_source.values()}) == 1, "EXACT_SOURCE_INVENTORY")
    base_path = pin(root, plan["base_plan"])
    base, base_sha = read(base_path), digest(base_path)
    need(base["classes"] == list(prior.CLASSES) and base["cuts"] == CUTS and
         plan["evaluation"]["fixed_cuts"] == CUTS and plan["runtime"] == base["runtime"] and
         plan["environment"] == base["environment"], "UNCHANGED_INPUT_RUNTIME_AND_DECISION")
    snapshot_path = pin(base_path.parent, base["snapshot"])
    snapshot_sha, snapshot = digest(snapshot_path), read(snapshot_path)
    rows, splits = snapshot["rows"], base["splits"]
    validate_splits(rows, splits)
    need(base["feature_contract"]["vocabulary_sha256"] == prior.VOCABULARY, "REGISTERED_NATIVE_VOCABULARY")
    need([e["split"] for e in plan["source_models"]] == list(prior.SPLIT_NAMES), "ALL_NINE_ORIGINAL_STARTS")
    expected_returns = ["COMPLETED.json", "COLD_REPLAY.json"] + [name + "/RETURNED.json" for name in prior.SPLIT_NAMES]
    need([e["name"] for e in plan["base_returns"]] == expected_returns, "ALL_ORIGINAL_RETURN_PINS")
    base_return_paths = {e["name"]: pin(root, e) for e in plan["base_returns"]}
    base_result_root = base_return_paths["COMPLETED.json"].parent
    need(all(p.resolve() == (base_result_root / name).resolve() for name, p in base_return_paths.items()),
         "ORIGINAL_RESULT_ROOT_IDENTITY")
    base_public = prior.project(base_path, base_result_root, base_source["ordered_posterior.py"].parent)
    previous = read(previous_public_result)
    for key in ("status", "primary_OOF144", "fixed_secondary_reports", "trained_models"):
        need(previous[key] == base_public[key], "FIRST_PUBLIC_TERMINAL_UNCHANGED")
    need(previous["evidence"]["plan_sha256"] == base_sha, "FIRST_PUBLIC_PLAN_IDENTITY")
    need(not (result_root / "FAILED.json").exists(), "FAILED_AUDIT_CANNOT_PROJECT_COMPLETE")
    started, complete, cold = (read(result_root / n) for n in ("STARTED.json", "COMPLETED.json", "COLD_REPLAY.json"))
    need(started["plan_sha256"] == plan_sha and started["planned_new_fits"] == complete["actual_new_fits"] == 9 and
         complete["actual_evaluation_rows"] == 360 and complete["maximum_workers"] == 3 and
         complete["original_fit_count"] == complete["original_nonconverged_count"] == 9 and
         len(complete["fits"]) == 9, "COMPLETE_BOUND_NINE_FIT_EXECUTION")
    need(all(complete[k] is False for k in ("automatic_promotion", "formal_G1", "product_qualification",
                                         "initial_optimizer_history_restored", "heldout_checkpoint_selection")) and
         complete["new_TTS_ASR_or_encoder_calls"] == 0, "COMPLETE_SCOPE_UNCHANGED")
    expected_binding = binding(base, base_sha, snapshot_sha, plan_sha)
    need(cold["passed"] is True and cold["fits"] == 0 and cold["audit_plan_sha256"] == plan_sha and
         cold["actual_replay_rows"] == 360 and cold["process_instance"] != started["process_instance"] and
         [r["split"] for r in cold["reports"]] == list(prior.SPLIT_NAMES), "FRESH_COMPLETE_COLD_REPLAY")
    verify_binding(cold["model_binding"], expected_binding)
    models, secondary, new_oof, old_oof, cold_public = [], {}, {}, {}, []
    return_hashes, saved_array_checks = [], []
    for number, (split, source_pin) in enumerate(zip(splits, plan["source_models"], strict=True), 1):
        index, folder = number - 1, result_root / split["name"]
        need(not (folder / "FAILED.json").exists(), "FAILED_WORKER_CANNOT_PROJECT_COMPLETE")
        original_return = read(base_return_paths[split["name"] + "/RETURNED.json"])
        originals = {k: pin(root, source_pin[k]) for k in ("model", "fit_return", "train_weights")}
        for key, field in (("model", "model_sha256"), ("fit_return", "fit_return_sha256"),
                           ("train_weights", "train_weights_sha256")):
            need(source_pin[key]["sha256"] == original_return[field], "ORIGINAL_START_RETURN_BINDING")
        verify_binding(original_return["model_binding"], binding(base, base_sha, snapshot_sha))
        initial_fit = read(originals["fit_return"])
        need(initial_fit == original_return["fit"] and initial_fit["converged"] is False and
             initial_fit["status"] == 1 and initial_fit["nit"] == 100 and
             initial_fit["gradient_infinity_norm"] > 1e-5, "ORIGINAL_NONSTATIONARY_TERMINAL")
        verify_weights(originals["train_weights"], rows, split["train"])
        worker, evaluation = read(folder / "RETURNED.json"), read(folder / "EVALUATION_RETURNED.json")
        for receipt in (worker, evaluation):
            need(receipt["split"] == split["name"] and receipt["kind"] == split["kind"], "EXACT_WORKER_SPLIT_IDENTITY")
            verify_binding(receipt["model_binding"], expected_binding)
        need(worker["plan_sha256"] == evaluation["audit_plan_sha256"] == plan_sha and
             evaluation["base_plan_sha256"] == base_sha, "AUDIT_RETURN_PLAN_IDENTITY")
        need(worker["source_return_sha256"] == digest(base_return_paths[split["name"] + "/RETURNED.json"]),
             "ORIGINAL_RETURN_HASH_BOUND_TO_WORKER")
        for key, field in (("model", "source_model_sha256"), ("fit_return", "source_fit_return_sha256"),
                           ("train_weights", "source_train_weights_sha256")):
            need(worker[field] == source_pin[key]["sha256"], "WORKER_EXACT_ORIGINAL_ARTIFACT")
        need(set(worker["artifacts"]) == set(ARTIFACTS) and worker["new_fit_attempts"] == 1 and
             worker["head_predictions"] == worker["new_neural_calls"] == 0, "COMPLETE_WORKER_ARTIFACTS_AND_SCOPE")
        for filename in ARTIFACTS:
            need(digest(folder / filename) == worker["artifacts"][filename], "WORKER_FIRST_RETURN_ARTIFACT_HASH")
        for filename, field in (("model.npz", "model_sha256"), ("RETURNED.json", "worker_return_sha256"),
                                ("FIT_RETURNED.json", "fit_return_sha256"), ("PREDICTIONS.npz", "predictions_sha256"),
                                ("ROW_RESULTS.json", "row_results_sha256")):
            need(digest(folder / filename) == evaluation[field], "EVALUATED_FIRST_RETURN_FILE_HASH")
        fit = read(folder / "FIT_RETURNED.json")
        need(fit == worker["fit"] == evaluation["fit"] and complete["fits"][index] ==
             {k: evaluation[k] for k in ("split", "kind", "model_sha256", "fit")}, "COMPLETE_EXACT_FIT_INVENTORY")
        train_parents = {rows[i]["parent"] for i in split["train"]}
        test_parents = {rows[i]["parent"] for i in split["test"]}
        need(evaluation["parent_overlap"] == len(train_parents & test_parents) == 0 and
             evaluation["formal_G1"] is False and evaluation["product_qualification"] is False and
             evaluation["new_TTS_ASR_or_encoder_calls"] == 0, "EVALUATED_SCOPE_AND_PARENT_EXCLUSION")
        fit_public = public_fit(folder, fit, initial_fit, model_values(originals["model"]),
                                prior.TRAIN_COUNTS[index], sum(rows[i]["frames"] for i in split["train"]))
        current_rows = read(folder / "ROW_RESULTS.json")
        initial_folder = base_result_root / split["name"]
        initial_rows = read(initial_folder / "ROW_RESULTS.json")
        new_numeric = saved_predictions(folder / "PREDICTIONS.npz", current_rows, split["test"], rows)
        old_numeric = saved_predictions(initial_folder / "PREDICTIONS.npz", initial_rows, split["test"], rows)
        candidate = prior.public_counts(evaluation["candidate"], current_rows, "candidate")
        initial = prior.public_counts(original_return["candidate"], initial_rows, "candidate")
        reference = prior.public_counts(evaluation["baseline"], current_rows, "baseline")
        need(reference == prior.public_counts(original_return["baseline"], initial_rows, "baseline"),
             "IDENTICAL_COMPLETE_R35_REFERENCE")
        if index < 6:
            for position, current_row, initial_row in zip(split["test"], current_rows, initial_rows, strict=True):
                need(position not in new_oof and position not in old_oof, "UNIQUE_OOF_ROWS")
                new_oof[position], old_oof[position] = current_row, initial_row
        else:
            name = ("held_FastPitch", "held_Paddle", "opened_R40_72")[index - 6]
            secondary[name] = {"scope": "opened_development_report_only", "candidate": candidate,
                               "initial_v1": initial, "fixed_R35": reference,
                               "same_row_comparison": comparison(candidate, initial, reference)}
        replay = cold["reports"][index]
        pe, se = prior.number(replay["max_probability_error"]), prior.number(replay["max_score_error"])
        need(replay["rows"] == prior.TEST_COUNTS[index] and replay["decisions_equal"] is True and
             0 <= pe <= 1e-10 and 0 <= se <= 1e-10, "COMPLETE_COLD_NUMERIC_TOLERANCE")
        cold_public.append({"model_number": number, "rows": prior.TEST_COUNTS[index],
                            "maximum_probability_error": pe, "maximum_sequence_score_error": se,
                            "decisions_equal": True})
        models.append({"model_number": number, "evaluation_role": ("whole_parent_OOF" if index < 6 else
                       ("held_FastPitch_and_parents", "held_Paddle_and_parents", "opened_R40_report_only")[index - 6]),
                       "training_rows": prior.TRAIN_COUNTS[index], "evaluation_rows": prior.TEST_COUNTS[index],
                       "known_training_parents": len(train_parents), "known_evaluation_parents": len(test_parents),
                       "known_parent_overlap": 0, "initial_model_sha256": source_pin["model"]["sha256"],
                       "final_model_sha256": prior.sha(evaluation["model_sha256"]), "optimizer": fit_public})
        return_hashes.append({"model_number": number, "worker_return_sha256": digest(folder / "RETURNED.json"),
                              "evaluation_return_sha256": digest(folder / "EVALUATION_RETURNED.json"),
                              "fit_return_sha256": digest(folder / "FIT_RETURNED.json"),
                              "predictions_sha256": digest(folder / "PREDICTIONS.npz"),
                              "row_results_sha256": digest(folder / "ROW_RESULTS.json")})
        saved_array_checks.append({"model_number": number, "initial_v1": old_numeric, "final_audit": new_numeric})
    need(sorted(new_oof) == sorted(old_oof) == list(range(909, 1053)), "COMPLETE_SAME_ROW_OOF144")
    primary_new, primary_old = [new_oof[i] for i in range(909, 1053)], [old_oof[i] for i in range(909, 1053)]
    candidate = prior.public_counts(complete["oof144_candidate"], primary_new, "candidate")
    initial = prior.public_counts(complete["oof144_initial_candidate"], primary_old, "candidate")
    reference = prior.public_counts(complete["oof144_baseline"], primary_new, "baseline")
    need(initial == base_public["primary_OOF144"]["candidate"] and
         reference == base_public["primary_OOF144"]["fixed_R35"], "ORIGINAL_COMPLETE_PRIMARY_UNCHANGED")
    checks = prior.progress_checks(candidate, reference)
    progress = all(checks.values())
    need(complete["development_checks"] == checks and complete["development_progress"] is progress,
         "UNCHANGED_DEVELOPMENT_DECISION")
    need(preregistration["saved_before_first_fit"] is True and preregistration["plan_sha256"] == plan_sha,
         "PREREGISTRATION_BEFORE_FIRST_FIT_BOUND")
    prereg = {"saved_before_first_fit": True, "plan_sha256": plan_sha,
              "archive_sha256": prior.sha(preregistration["archive_sha256"]),
              "archive_bytes": prior.integer(preregistration["archive_bytes"], 1),
              "payload_files": prior.integer(preregistration["payload_files"], 1)}
    completed_at, started_at = datetime.fromisoformat(complete["created_at"]), datetime.fromisoformat(started["created_at"])
    need(completed_at.tzinfo is not None and started_at.tzinfo is not None and completed_at >= started_at,
         "ACTUAL_AWARE_COMPLETION_TIMESTAMP")
    all_stationary = all(m["optimizer"]["stationary"] for m in models)
    source_list = lambda values: [{"filename": name, "sha256": digest(path), "bytes": path.stat().st_size}
                                  for name, path in sorted(values.items())]
    return {"schema": PUBLIC_SCHEMA,
        "status": "DEVELOPMENT_PROGRESS_CRITERIA_MET" if progress else "DEVELOPMENT_CRITERIA_NOT_MET",
        "scope": "Independent optimization audit on already exposed synthetic development; first v1 terminal retained.",
        "completed_at_utc": completed_at.astimezone(timezone.utc).isoformat(),
        "completed_at_beijing": completed_at.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(),
        "method": {"name": METHOD["name"], "unchanged_objective": "original weighted sequence NLL plus L2",
            "class_order": list(prior.CLASSES), "input_dimensions": 392, "states_per_class": 5,
            "weight_constraint": "zero_feature_mean_per_class_state", "l2": .001,
            "training_weights": "equal class mass then equal known-parent mass within class",
            "initialization": METHOD["initialization"], "optimizer": "L-BFGS-B",
            "optimizer_options": dict(METHOD["optimizer_options"]), "decision": dict(CUTS),
            "stationary_gradient_infinity_norm_at_most": 1e-5,
            "scores_are_independently_calibrated_probabilities": False,
            "host_encoder_required": "24-layer hidden-size-1024 Wav2Vec2ForCTC; not standalone KWS or SSC305-qualified."},
        "execution": {"actual_new_warm_start_fits": 9, "original_v1_fits_retained": 9,
            "actual_objective_evaluations": sum(m["optimizer"]["nfev"] for m in models),
            "actual_accepted_optimizer_iterations": sum(m["optimizer"]["nit"] for m in models),
            "initial_objective_evaluations_included_in_budget": 9,
            "optimizer_success_heads": sum(m["optimizer"]["optimizer_success"] for m in models),
            "stationary_heads": sum(m["optimizer"]["stationary"] for m in models),
            "budget_exhausted_heads": sum(m["optimizer"]["budget_exhausted"] for m in models),
            "new_TTS_calls": 0, "new_ASR_calls": 0, "new_neural_encoder_calls": 0,
            "first_head_prediction_rows": 360, "registered_cold_head_prediction_rows": 360,
            "maximum_parallel_single_thread_workers": 3, "elapsed_execution_seconds": prior.number(complete["seconds"]),
            "model_selection_or_threshold_search": False, "automatic_retry": False,
            "count_scope": "This registered nine-fit audit and its first successful cold replay only; separate independent replays must be accounted separately."},
        "primary_OOF144": {"candidate": candidate, "initial_v1": initial, "fixed_R35": reference,
            "development_checks": checks, "development_progress": progress,
            "same_row_comparison": comparison(candidate, initial, reference)},
        "fixed_secondary_reports": secondary, "trained_models": models,
        "scientific_interpretation": interpretation(all_stationary, progress),
        "cold_replay": {"passed": True, "new_fits": 0, "head_prediction_rows": 360, "models": cold_public,
                        "meaning": "Numerical reproducibility only; not scientific or product qualification."},
        "saved_array_readback": {"new_fits": 0, "new_objective_calls": 0, "new_classifier_predictions": 0,
            "new_encoder_calls": 0, "algebraic_saved_softmax_rows_checked": 720, "models": saved_array_checks},
        "limits": {
            "optimization": "A small gradient is a local stopping criterion, not proof of a global optimum; ftol success and gradient stationarity are reported separately.",
            "warm_start": "The original optimizer history was not saved. These are nine new warm-start fits with reset L-BFGS memory, not an exact optimizer resumption.",
            "exposure": "All evaluation rows were already exposed in development; no new blind qualification is created.",
            "raw_comparison": "Both sequence heads use 13-class argmax. R35 raw uses a family/pair readout; these raw definitions are not ranked against one another.",
            "engine_reference": "R35 training included the held engines; its saved accepted-label results are contextual references, not equally isolated transfer fits.",
            "source_truth": "Synthetic intentions are labels; latent states and encoder posteriors do not independently verify emitted phonemes or pronunciation completeness.",
            "source_identity": "Known canonical parents are grouped; physical donor overlap across corpora remains unestablished.",
            "R40_terminal": "CAL_SCIENTIFIC_REJECTED remains unchanged; the opened72 are report-only and never become fresh CAL or BLIND.",
            "first_v1_terminal": "The fixed 100-iteration first study remains unchanged; this audit neither replaces nor conceals its failed result.",
            "deployment": "No continuous-stream FAR/FRR, real-room behavior, independent real-voice generalization, or SSC305 performance has been established."},
        "evidence": {"audit_plan_sha256": plan_sha, "base_plan_sha256": base_sha,
            "snapshot_sha256": snapshot_sha, "input_vocabulary_sha256": prior.VOCABULARY,
            "code": source_list(source), "unchanged_base_code": source_list(base_source),
            "first_public_terminal_sha256": digest(previous_public_result), "preregistration_archive": prereg,
            "original_inputs": {"ctc_archive_sha256": prior.sha(base["original_evidence"]["ctc_archive_sha256"]),
                "r40_full_manifest_sha256": prior.sha(base["original_evidence"]["r40_full_manifest_sha256"])},
            "completed_sha256": digest(result_root / "COMPLETED.json"),
            "cold_replay_sha256": digest(result_root / "COLD_REPLAY.json"), "model_returns": return_hashes},
        "formal_G1": False, "formal_G2": False, "training_authority": False,
        "product_qualification": False, "automatic_promotion": False,
        "public_boundary": "Only fixed methods, whole-cohort class/engine aggregates, numbered optimization summaries and hashes; no row/person/native-program identities, text, arrays, weights, private paths or storage identifiers."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--previous-public-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = project(args.plan, args.result, read(args.preregistration), args.previous_public_result)
    with args.output.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": value["status"], "sha256": digest(args.output),
                      "actual_new_warm_start_fits": value["execution"]["actual_new_warm_start_fits"],
                      "new_fits_for_projection": 0, "new_predictions_for_projection": 0}))


if __name__ == "__main__":
    main()
