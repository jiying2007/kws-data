"""Constructed saved-file checks only; zero model fits and predictions."""
from collections import Counter
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

import project_ordered_results as prior
import project_optimization_audit as p
from test_project_ordered_results import build as build_prior, augmented_counts, SECRET


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))


def save_model(path, values):
    out = io.BytesIO()
    np.lib.format.write_array(out, values, allow_pickle=False)
    payload = out.getvalue()
    metadata = {"schema": "ordered-posterior-v1", "weight_shape": [13, 5, 392], "dtype": "float64",
                "weight_constraint": "zero_feature_mean_per_class_state",
                "weights_sha256": hashlib.sha256(payload).hexdigest(), "private_path": SECRET}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("weights.npy", payload)
        archive.writestr("metadata.json", json.dumps(metadata))


def decision(vector):
    best = int(np.argmax(vector))
    gap = float(vector[best] - np.max(np.delete(vector, best)))
    return {"raw": prior.CLASSES[best], "prediction": prior.CLASSES[best] if best < 8 and
            vector[best] >= .5 and gap > .15 else "OTHER",
            "normalized_discriminant": float(vector[best]), "gap": gap}


def save_predictions(folder, indices, rr, maximum):
    probabilities = np.full((len(indices), 13), (1 - maximum) / 12, dtype=np.float64)
    for i, row in enumerate(rr):
        probabilities[i, prior.CLASSES.index(row["truth"])] = maximum
        row["candidate"] = decision(probabilities[i])
    np.savez(folder / "PREDICTIONS.npz", indices=np.array(indices), probabilities=probabilities,
             scores=np.log(probabilities))
    write(folder / "ROW_RESULTS.json", rr)


def summary(parameters, gradient, objective):
    return {"objective": objective, "gradient_l2_norm": float(np.linalg.norm(gradient)),
            "gradient_infinity_norm": float(np.max(np.abs(gradient))),
            "parameters_sha256": p.array_sha(parameters), "gradient_sha256": p.array_sha(gradient)}


def build(root):
    base_path, base_result, base_code = build_prior(root)
    base = prior.read(base_path)
    snapshot_path = root / "snapshot.json"
    snapshot = prior.read(snapshot_path)
    rows = snapshot["rows"]
    for index, row in enumerate(rows):
        row.update(frames=5, pcm_sha256=hashlib.sha256(str(index).encode()).hexdigest())
    write(snapshot_path, snapshot)
    base["snapshot"]["sha256"] = prior.digest(snapshot_path)
    base["runtime"], base["environment"] = {"test_runtime": SECRET}, {"private_environment": SECRET}
    write(base_path, base)
    base_sha = prior.digest(base_path)
    started = prior.read(base_result / "STARTED.json")
    started["plan_sha256"] = base_sha
    write(base_result / "STARTED.json", started)
    initial = np.zeros((13, 5, 392), dtype=np.float64)
    gradient = np.zeros(initial.size, dtype=np.float64)
    gradient[:2] = [.003, -.003]
    initial_summary = summary(initial.ravel(), gradient, 1.5)
    inventory, old_oof = [], {}
    for split in base["splits"]:
        folder = base_result / split["name"]
        rr = prior.read(folder / "ROW_RESULTS.json")
        save_predictions(folder, split["test"], rr, .4)
        save_model(folder / "model.npz", initial)
        train_rows = [rows[i] for i in split["train"]]
        cells = Counter((r["label"], r["parent"]) for r in train_rows)
        parents = {c: {r["parent"] for r in train_rows if r["label"] == c} for c in prior.CLASSES}
        weights = np.array([1. / (13 * len(parents[r["label"]]) * cells[r["label"], r["parent"]])
                            for r in train_rows])
        np.savez(folder / "TRAIN_WEIGHTS.npz", indices=np.array(split["train"]), weights=weights)
        fit = prior.read(folder / "FIT_RETURNED.json")
        fit.update({k: initial_summary[k] for k in ("objective", "gradient_l2_norm", "gradient_infinity_norm")})
        fit["frame_count"] = len(train_rows) * 5
        write(folder / "FIT_RETURNED.json", fit)
        ret = prior.read(folder / "RETURNED.json")
        ret["fit"], ret["candidate"] = fit, augmented_counts(rr, "candidate")
        ret["model_binding"] = p.binding(base, base_sha, prior.digest(snapshot_path))
        for name, key in (("model.npz", "model_sha256"), ("PREDICTIONS.npz", "predictions_sha256"),
                          ("TRAIN_WEIGHTS.npz", "train_weights_sha256"), ("ROW_RESULTS.json", "row_results_sha256"),
                          ("FIT_RETURNED.json", "fit_return_sha256")):
            ret[key] = prior.digest(folder / name)
        write(folder / "RETURNED.json", ret)
        inventory.append({k: ret[k] for k in ("split", "kind", "model_sha256", "fit")})
        if split["kind"] == "parent":
            old_oof.update(zip(split["test"], rr))
    original_complete = prior.read(base_result / "COMPLETED.json")
    original_complete["fits"] = inventory
    original_complete["oof144_candidate"] = augmented_counts([old_oof[i] for i in range(909, 1053)], "candidate")
    original_complete["development_checks"] = prior.progress_checks(original_complete["oof144_candidate"], original_complete["oof144_baseline"])
    original_complete["development_progress"] = all(original_complete["development_checks"].values())
    write(base_result / "COMPLETED.json", original_complete)
    previous_public_path = root / "previous-public.json"
    write(previous_public_path, prior.project(base_path, base_result, base_code))
    audit_root = root / "audit"
    audit_root.mkdir()
    source = audit_root / "source"
    source.mkdir()
    def file_pin(path):
        import os
        return {"path": os.path.relpath(path, audit_root), "sha256": prior.digest(path), "private_uri": SECRET}
    new_code = []
    for name in ("optimization_audit.py", "run_optimization_audit.py"):
        target = source / name
        target.write_text("# Invented source identity; no classifier code.\n")
        new_code.append(dict(file_pin(target), name=name))
    source_models = [{"split": split["name"], **{key: file_pin(base_result / split["name"] / name)
                    for key, name in (("model", "model.npz"), ("fit_return", "FIT_RETURNED.json"),
                                      ("train_weights", "TRAIN_WEIGHTS.npz"))}} for split in base["splits"]]
    return_names = ["COMPLETED.json", "COLD_REPLAY.json"] + [s["name"] + "/RETURNED.json" for s in base["splits"]]
    plan = {"schema": p.SCHEMA, "method": p.METHOD, "fits": 9, "parallel_workers": 3,
            "maximum_seconds": 5400, "maximum_seconds_per_fit": 4500, "maximum_new_objective_evaluations": 13500,
            "planned_final_prediction_rows": 360, "planned_cold_prediction_rows": 360,
            "automatic_promotion": False, "formal_G1": False, "product_qualification": False,
            "protected_BLIND_or_G5_access": False, "new_TTS_ASR_or_encoder_calls": 0,
            "evaluation": {"fixed_cuts": p.CUTS}, "runtime": base["runtime"], "environment": base["environment"],
            "code": new_code, "base_code": [dict(file_pin(base_code / name), name=name) for name in
                                            ("ordered_posterior.py", "run_development.py")],
            "base_plan": file_pin(base_path), "source_models": source_models,
            "base_returns": [dict(file_pin(base_result / name), name=name) for name in return_names],
            "raw_native_text": SECRET}
    plan_path = audit_root / "PLAN.json"
    write(plan_path, plan)
    plan_sha = prior.digest(plan_path)
    result = audit_root / "result"
    result.mkdir()
    binding = p.binding(base, base_sha, prior.digest(snapshot_path), plan_sha)
    write(result / "STARTED.json", {"plan_sha256": plan_sha, "planned_new_fits": 9,
          "created_at": "2026-12-05T15:59:00+00:00", "process_instance": SECRET + "first"})
    finals, cold, new_oof = [], [], {}
    for index, split in enumerate(base["splits"]):
        folder = result / split["name"]
        folder.mkdir()
        terminal = initial.ravel().copy()
        terminal[:2] = [.1, -.1]
        final_gradient = gradient * .0001
        terminal_summary = summary(terminal, final_gradient, 1.)
        np.savez(folder / "INITIAL_RETURN.npz", parameters=initial.ravel(), gradient=gradient, objective=np.asarray(1.5))
        np.savez(folder / "TERMINAL_RETURN.npz", parameters=terminal, gradient=final_gradient, objective=np.asarray(1.))
        evaluations = [dict(initial_summary, nfev=1, accepted_iterations=0),
                       dict(terminal_summary, nfev=2, accepted_iterations=0)]
        accepted = [dict(initial_summary, nit=0, nfev=1), dict(terminal_summary, nit=1, nfev=2)]
        for name, entries in (("EVALUATIONS.jsonl", evaluations), ("ACCEPTED_ITERATES.jsonl", accepted)):
            (folder / name).write_text("\n".join(json.dumps(dict(e, private_debug=SECRET)) for e in entries) + "\n")
        save_model(folder / "model.npz", terminal.reshape(13, 5, 392))
        fit = {"schema": p.SCHEMA + "-fit", "method": p.METHOD, "numerical_failure": None,
               "optimizer_failure": None, "retry_count": 0, "heldout_rows_predicted": 0, "new_neural_calls": 0,
               "lbfgs_history_restored": False, "initialization": p.METHOD["initialization"],
               "sample_count": len(split["train"]), "frame_count": 5 * len(split["train"]),
               "weight_shape": [13, 5, 392], "sample_weight_sum": 1., "nit": 1, "nfev": 2,
               "completed_function_evaluations": 2, "status": 0, "optimizer_success": True,
               "budget_exhausted": False, "stationary": True, "initial_return": initial_summary,
               "terminal_return": terminal_summary, "objective_decrease": .5, "message": SECRET,
               "elapsed_seconds": .2, **{k: terminal_summary[k] for k in
                                         ("objective", "gradient_l2_norm", "gradient_infinity_norm")}}
        write(folder / "FIT_RETURNED.json", fit)
        worker = {"split": split["name"], "kind": split["kind"], "model_binding": binding,
                  "plan_sha256": plan_sha, "fit": fit, "new_fit_attempts": 1, "head_predictions": 0,
                  "new_neural_calls": 0, "source_return_sha256": prior.digest(base_result / split["name"] / "RETURNED.json"),
                  "source_model_sha256": source_models[index]["model"]["sha256"],
                  "source_fit_return_sha256": source_models[index]["fit_return"]["sha256"],
                  "source_train_weights_sha256": source_models[index]["train_weights"]["sha256"],
                  "artifacts": {name: prior.digest(folder / name) for name in p.ARTIFACTS}, "private_path": SECRET}
        write(folder / "RETURNED.json", worker)
        rr = prior.read(base_result / split["name"] / "ROW_RESULTS.json")
        save_predictions(folder, split["test"], rr, .8)
        evaluated = {"split": split["name"], "kind": split["kind"], "model_binding": binding,
                     "audit_plan_sha256": plan_sha, "base_plan_sha256": base_sha, "fit": fit,
                     "candidate": augmented_counts(rr, "candidate"), "baseline": augmented_counts(rr, "baseline"),
                     "parent_overlap": 0, "formal_G1": False, "product_qualification": False,
                     "new_TTS_ASR_or_encoder_calls": 0, "private_transcript": SECRET}
        for name, key in (("model.npz", "model_sha256"), ("RETURNED.json", "worker_return_sha256"),
                          ("FIT_RETURNED.json", "fit_return_sha256"), ("PREDICTIONS.npz", "predictions_sha256"),
                          ("ROW_RESULTS.json", "row_results_sha256")):
            evaluated[key] = prior.digest(folder / name)
        write(folder / "EVALUATION_RETURNED.json", evaluated)
        finals.append({k: evaluated[k] for k in ("split", "kind", "model_sha256", "fit")})
        cold.append({"split": split["name"], "rows": len(rr), "max_probability_error": 0.,
                     "max_score_error": 0., "decisions_equal": True, "private_debug": SECRET})
        if index < 6:
            new_oof.update(zip(split["test"], rr))
    primary = [new_oof[i] for i in range(909, 1053)]
    current, reference = augmented_counts(primary, "candidate"), augmented_counts(primary, "baseline")
    checks = prior.progress_checks(current, reference)
    write(result / "COMPLETED.json", {"actual_new_fits": 9, "actual_evaluation_rows": 360,
          "maximum_workers": 3, "original_fit_count": 9, "original_nonconverged_count": 9, "fits": finals,
          "automatic_promotion": False, "formal_G1": False, "product_qualification": False,
          "initial_optimizer_history_restored": False, "heldout_checkpoint_selection": False,
          "new_TTS_ASR_or_encoder_calls": 0, "oof144_candidate": current, "oof144_baseline": reference,
          "oof144_initial_candidate": original_complete["oof144_candidate"], "development_checks": checks,
          "development_progress": all(checks.values()), "created_at": "2026-12-05T16:02:00+00:00", "seconds": 180.})
    write(result / "COLD_REPLAY.json", {"passed": True, "fits": 0, "audit_plan_sha256": plan_sha,
          "actual_replay_rows": 360, "process_instance": SECRET + "cold", "reports": cold, "model_binding": binding})
    prereg = {"saved_before_first_fit": True, "plan_sha256": plan_sha, "archive_sha256": "a" * 64,
              "archive_bytes": 999, "payload_files": 59, "private_library_id": SECRET}
    return plan_path, result, prereg, previous_public_path


class ProjectionTests(unittest.TestCase):
    def test_complete_projection_counts_privacy_and_actual_beijing_date(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = build(Path(temporary))
            before = prior.digest(args[3])
            value = p.project(*args)
            encoded = json.dumps(value)
            for secret in (SECRET, "by_parent", "/workspace/", "libfile_"):
                self.assertNotIn(secret, encoded)
            self.assertEqual(prior.digest(args[3]), before)
            self.assertEqual(value["primary_OOF144"]["candidate"]["own_total"], 96)
            self.assertEqual(value["primary_OOF144"]["initial_v1"]["own_total"], 0)
            self.assertEqual(value["primary_OOF144"]["fixed_R35"]["own_total"], 96)
            self.assertEqual(value["primary_OOF144"]["candidate"]["controls_rejected"], 48)
            self.assertEqual(value["execution"]["actual_new_warm_start_fits"], 9)
            self.assertEqual(value["execution"]["actual_objective_evaluations"], 18)
            self.assertEqual(value["execution"]["stationary_heads"], 9)
            self.assertEqual(value["saved_array_readback"]["algebraic_saved_softmax_rows_checked"], 720)
            self.assertEqual(value["completed_at_beijing"], "2026-12-06T00:02:00+08:00")
            self.assertFalse(value["formal_G1"])
            self.assertFalse(value["product_qualification"])

    def test_recorded_failure_missing_cold_and_extra_fit_cannot_project(self):
        for mutation in ("failed", "missing_cold", "extra_fit"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                args = build(Path(temporary))
                if mutation == "failed":
                    write(args[1] / "FAILED.json", {"private_error": SECRET})
                elif mutation == "missing_cold":
                    (args[1] / "COLD_REPLAY.json").unlink()
                else:
                    c = prior.read(args[1] / "COMPLETED.json")
                    c["fits"].append(copy.deepcopy(c["fits"][0]))
                    write(args[1] / "COMPLETED.json", c)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    p.project(*args)

    def test_wrong_numeric_decision_and_raw_score_softmax_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = build(Path(temporary))
            plan = prior.read(args[0])
            base_path = args[0].parent / plan["base_plan"]["path"]
            base = prior.read(base_path)
            rows = prior.read(base_path.parent / base["snapshot"]["path"])["rows"]
            split = base["splits"][0]
            folder = args[1] / split["name"]
            rr = prior.read(folder / "ROW_RESULTS.json")
            rr[0]["candidate"]["prediction"] = "OTHER"
            with self.assertRaisesRegex(ValueError, "SAVED_FIXED_DECISION"):
                p.saved_predictions(folder / "PREDICTIONS.npz", rr, split["test"], rows)
            rr = prior.read(folder / "ROW_RESULTS.json")
            with np.load(folder / "PREDICTIONS.npz") as saved:
                arrays = {k: saved[k] for k in saved.files}
            arrays["scores"][0, 0] += 1.
            np.savez(folder / "PREDICTIONS.npz", **arrays)
            with self.assertRaisesRegex(ValueError, "SAVED_SCORE_SOFTMAX"):
                p.saved_predictions(folder / "PREDICTIONS.npz", rr, split["test"], rows)

    def test_inconsistent_success_stationarity_and_trace_cannot_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = build(Path(temporary))
            folder = args[1] / "person-01"
            fit = prior.read(folder / "FIT_RETURNED.json")
            plan = prior.read(args[0])
            source = plan["source_models"][0]
            initial_fit = prior.read(args[0].parent / source["fit_return"]["path"])
            initial = p.model_values(args[0].parent / source["model"]["path"])
            for field, value, message in (("optimizer_success", False, "CONSISTENT_OPTIMIZER"),
                                          ("stationary", False, "TRUTHFUL_DECREASE"),
                                          ("objective_decrease", 999., "TRUTHFUL_DECREASE")):
                wrong = dict(fit, **{field: value})
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                    p.public_fit(folder, wrong, initial_fit, initial, 1029, 5145)
            accepted = p.read_trace(folder / "ACCEPTED_ITERATES.jsonl")
            accepted[-1]["parameters_sha256"] = "0" * 64
            (folder / "ACCEPTED_ITERATES.jsonl").write_text("\n".join(json.dumps(x) for x in accepted))
            with self.assertRaisesRegex(ValueError, "ACCEPTED_ITERATE_BINDS"):
                p.public_fit(folder, fit, initial_fit, initial, 1029, 5145)

    def test_changed_first_terminal_and_missing_preregistration_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = build(Path(temporary))
            wrong = dict(args[2], saved_before_first_fit=False)
            with self.assertRaisesRegex(ValueError, "PREREGISTRATION_BEFORE"):
                p.project(args[0], args[1], wrong, args[3])
            previous = prior.read(args[3])
            previous["primary_OOF144"]["candidate"]["own_total"] += 1
            write(args[3], previous)
            with self.assertRaisesRegex(ValueError, "FIRST_PUBLIC_TERMINAL"):
                p.project(*args)

    def test_passed_development_never_claims_qualification(self):
        for stationary in (False, True):
            text = p.interpretation(stationary, True)
            self.assertIn("do not establish", text["qualification"])
            self.assertEqual(text["registered_gradient_criterion_met_for_all_models"], stationary)


if __name__ == "__main__":
    unittest.main()
