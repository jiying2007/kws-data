"""Independently read saved arrays; no classifier forward or optimizer call.

Run only after all planned fits and cold replay have completed. This verifies
stored score normalization, fixed decisions, class/parent weights and checkpoint
array integrity. It does not establish model quality or perform another replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

import project_ordered_results as public


def audit(plan_path, result_root, code_root):
    projected = public.project(plan_path, result_root, code_root)
    plan_path, result_root = Path(plan_path), Path(result_root)
    plan = public.read(plan_path)
    snapshot = public.read(plan_path.parent / plan["snapshot"]["path"])
    rows, reports = snapshot["rows"], []
    for number, split in enumerate(plan["splits"], 1):
        folder = result_root / split["name"]
        report = public.read(folder / "RETURNED.json")
        row_results = public.read(folder / "ROW_RESULTS.json")
        with np.load(folder / "PREDICTIONS.npz", allow_pickle=False) as saved:
            public.need(set(saved.files) == {"indices", "probabilities", "scores"}, "EXACT_PREDICTION_ARRAYS")
            public.need(saved["indices"].tolist() == split["test"], "SAVED_ROW_ORDER")
            probabilities, scores = saved["probabilities"], saved["scores"]
            expected_shape = (len(split["test"]), 13)
            public.need(probabilities.shape == scores.shape == expected_shape and
                        probabilities.dtype == scores.dtype == np.float64 and
                        np.isfinite(probabilities).all() and np.isfinite(scores).all(), "FINITE_FLOAT64_PREDICTIONS")
            shifted = scores - np.max(scores, axis=1, keepdims=True)
            recomputed = np.exp(shifted)
            recomputed /= np.sum(recomputed, axis=1, keepdims=True)
            probability_error = float(np.max(np.abs(recomputed - probabilities)))
            public.need(probability_error <= 1e-12, "SAVED_SOFTMAX_INCONSISTENCY")
            public.need(np.all(probabilities >= 0) and
                        np.allclose(probabilities.sum(axis=1), 1., atol=1e-12, rtol=0), "SAVED_SIMPLEX")
            changed = 0
            for vector, row in zip(probabilities, row_results, strict=True):
                winner = int(np.argmax(vector))
                others = np.concatenate((vector[:winner], vector[winner + 1:]))
                gap = float(vector[winner] - np.max(others))
                predicted = public.CLASSES[winner] if winner < 8 and vector[winner] >= .5 and gap > .15 else "OTHER"
                saved_row = row["candidate"]
                changed += (saved_row["raw"] != public.CLASSES[winner] or saved_row["prediction"] != predicted)
                public.need(saved_row["normalized_discriminant"] == float(vector[winner]) and
                            saved_row["gap"] == gap, "SAVED_DECISION_SCALARS")
            public.need(changed == 0, "SAVED_DECISION_DIFFERENCES")
        selected = [rows[i] for i in split["train"]]
        cell_counts = Counter((r["label"], r["parent"]) for r in selected)
        parent_counts = {c: len({r["parent"] for r in selected if r["label"] == c}) for c in public.CLASSES}
        expected_weights = np.array([1. / (13 * parent_counts[r["label"]] * cell_counts[r["label"], r["parent"]])
                                     for r in selected], dtype=np.float64)
        with np.load(folder / "TRAIN_WEIGHTS.npz", allow_pickle=False) as saved:
            public.need(set(saved.files) == {"indices", "weights"} and saved["indices"].tolist() == split["train"],
                        "SAVED_TRAINING_WEIGHT_ORDER")
            weights = saved["weights"]
            public.need(weights.shape == expected_weights.shape and weights.dtype == np.float64 and
                        np.isfinite(weights).all(), "SAVED_TRAINING_WEIGHT_GEOMETRY")
            weight_error = float(np.max(np.abs(weights - expected_weights)))
            public.need(weight_error <= 1e-15, "SAVED_GROUP_CLASS_WEIGHT_DIFFERENCE")
        with zipfile.ZipFile(folder / "model.npz") as archive:
            public.need(sorted(archive.namelist()) == ["metadata.json", "weights.npy"], "EXACT_MODEL_MEMBERS")
            metadata = json.loads(archive.read("metadata.json"))
            payload = archive.read("weights.npy")
        model_weights = np.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)
        public.need(model_weights.shape == (13, 5, 392) and model_weights.dtype == np.float64 and
                    np.isfinite(model_weights).all(), "FINITE_FLOAT64_MODEL_GEOMETRY")
        mean_error = float(np.max(np.abs(model_weights.mean(axis=-1))))
        public.need(mean_error <= 1e-12 * max(1., float(np.max(np.abs(model_weights)))), "ZERO_FEATURE_MEAN_CONSTRAINT")
        public.need(metadata["schema"] == "ordered-posterior-v1" and metadata["weight_shape"] == [13, 5, 392] and
                    metadata["dtype"] == "float64" and metadata["weight_constraint"] == "zero_feature_mean_per_class_state" and
                    metadata["weights_sha256"] == hashlib.sha256(payload).hexdigest(), "MODEL_METADATA_BINDING")
        reports.append({"model_number": number, "model_sha256": report["model_sha256"],
                        "training_rows": len(split["train"]), "prediction_rows": len(split["test"]),
                        "maximum_saved_softmax_difference": probability_error, "saved_decision_differences": changed,
                        "maximum_saved_training_weight_difference": weight_error,
                        "maximum_model_feature_mean": mean_error})
    return {"schema": "kws-ordered-posterior-saved-numeric-audit-v1", "passed": True,
            "plan_sha256": public.digest(plan_path),
            "completed_result_sha256": public.digest(result_root / "COMPLETED.json"),
            "cold_result_sha256": public.digest(result_root / "COLD_REPLAY.json"),
            "whole_models_read": 9, "saved_prediction_rows_checked": sum(public.TEST_COUNTS),
            "new_fits": 0, "new_classifier_forward_calls": 0, "new_encoder_calls": 0,
            "algebraic_score_normalizations": sum(public.TEST_COUNTS),
            "scope": "Complete saved-array and decision readback, not an independent classifier forward or scientific qualification.",
            "development_status_unchanged": projected["status"], "models": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.plan, args.result, args.code_root)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": result["passed"], "sha256": public.digest(args.output),
                      "new_classifier_forward_calls": 0, "new_fits": 0}))


if __name__ == "__main__":
    main()
