"""Constructed saved-file fixtures only: zero model fits and predictions."""
from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest

import project_ordered_results as p


SECRET = "PRIVATE_SENTINEL_NATIVE_TEXT_AND_PERSON_AND_LIBRARY_ID"


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


def augmented_counts(rows, which):
    result = p.counts(rows, which)
    result["by_engine"] = {e: p.counts([r for r in rows if r["engine"] == e], which)
                           for e in sorted({r["engine"] for r in rows})}
    result["by_parent"] = {SECRET: {"native_text": SECRET}}
    result["unregistered_debug"] = SECRET
    return result


def build(root):
    code = root / "code"
    code.mkdir()
    source_pins = []
    for name in ("ordered_posterior.py", "run_development.py"):
        (code / name).write_text("# Constructed projection fixture; no executable model.\n")
        source_pins.append({"name": name, "sha256": p.digest(code / name), "private_debug": SECRET})
    fast, paddle = tuple(p.ENGINES)
    rows = []
    def add(cohort, parent, engine, label):
        i = len(rows)
        rows.append({"id": SECRET + str(i), "cohort": cohort, "parent": parent, "engine": engine,
                     "label": label, "access_scope": "opened_development", "transcript": SECRET,
                     "baseline": {"raw": label if label in p.NAMES else "OTHER",
                                  "prediction": label if label in p.NAMES else "OTHER"}})
    for i in range(909):
        add("legacy", "old" + str(i % 54), fast if i < 372 else paddle if i < 556 else "other", p.CLASSES[i % 13])
    for person in range(6):
        partial = "PARTIAL_M" if person % 2 == 0 else "PARTIAL_V"
        for engine in (fast, paddle):
            for label in p.NAMES + ("HEY", partial, "OPEN_HEY", "OPEN_PLAIN"):
                add("opened144", SECRET + "opened-parent" + str(person), engine, label)
    for person in range(6):
        for label in p.NAMES + ("HEY", "PARTIAL_M", "OPEN_HEY", "OPEN_PLAIN"):
            add("r40_report_only", SECRET + "report-parent" + str(person), fast if person % 2 == 0 else paddle, label)
    write(root / "snapshot.json", {"rows": rows, "private_path": SECRET})
    splits = []
    for number, parent in enumerate(sorted({r["parent"] for r in rows[909:1053]})):
        splits.append(dict(name=p.SPLIT_NAMES[number], kind="parent",
            train=[i for i in range(1053) if rows[i]["parent"] != parent],
            test=[i for i in range(909, 1053) if rows[i]["parent"] == parent]))
    for offset, engine in enumerate((fast, paddle), 6):
        test = [i for i in range(909, 1053) if rows[i]["engine"] == engine]
        blocked = {rows[i]["parent"] for i in test}
        train = [i for i in range(1053) if rows[i]["engine"] != engine and rows[i]["parent"] not in blocked]
        splits.append(dict(name=p.SPLIT_NAMES[offset], kind="engine_and_parent", train=train, test=test))
    splits.append(dict(name=p.SPLIT_NAMES[-1], kind="opened_report_only", train=list(range(1053)), test=list(range(1053, 1125))))
    plan = {"schema": "kws-ordered-posterior-opened-development-v1", "fits": 9, "classes": list(p.CLASSES),
            "cuts": {"posterior_at_least": .5, "gap_strictly_above": .15}, "formal_G1": False,
            "product_qualification": False, "feature_contract": {"vocabulary_sha256": p.VOCABULARY},
            "code": source_pins, "splits": splits, "snapshot": {"path": "snapshot.json", "sha256": p.digest(root / "snapshot.json")},
            "secondary": {"readout_complementarity": "Explicit fixture registration"},
            "original_evidence": {"ctc_archive_sha256": "a" * 64, "ctc_verified_payloads": 1740,
                                  "r40_full_manifest_sha256": "b" * 64, "r40_restored_members": 5389},
            "private_plan_identity": SECRET}
    path = root / "PLAN.json"
    write(path, plan)
    plan_sha = p.digest(path)
    result = root / "result"
    result.mkdir()
    write(result / "STARTED.json", {"plan_sha256": plan_sha, "planned_fits": 9, "pid": 100})
    inventory, cold, primary = [], [], {}
    for i, split in enumerate(splits):
        folder = result / split["name"]
        folder.mkdir()
        rr = []
        for index in split["test"]:
            src = rows[index]
            row = {"id": src["id"], "truth": src["label"], "parent": src["parent"], "engine": src["engine"],
                   "baseline": src["baseline"], "candidate": {"raw": src["label"], "prediction": "OTHER"},
                   "raw_transcript": SECRET, "native_ids": [999999]}
            rr.append(row)
            if i < 6:
                primary[index] = row
        fit = {"schema": "ordered-posterior-v1-fit", "converged": False, "status": 1,
               "message": SECRET, "nit": 100, "nfev": 103, "completed_function_evaluations": 103,
               "objective": 1.5, "gradient_l2_norm": .01, "gradient_infinity_norm": .003,
               "numerical_failure": None, "optimizer_failure": None, "sample_count": len(split["train"]),
               "frame_count": 10000, "weight_shape": [13, 5, 392], "sample_weight_sum": 1.,
               "l2": .001, "initialization": "zeros", "weight_constraint": "zero_feature_mean_per_class_state",
               "optimizer": "L-BFGS-B", "retry_count": 0, "heldout_checkpoint_selection": False}
        write(folder / "FIT_RETURNED.json", fit)
        write(folder / "ROW_RESULTS.json", rr)
        for name in ("model.npz", "PREDICTIONS.npz", "TRAIN_WEIGHTS.npz"):
            (folder / name).write_bytes(b"constructed fixture only, not model data\n")
        returned = {"split": split["name"], "kind": split["kind"], "fit": fit,
            "candidate": augmented_counts(rr, "candidate"), "baseline": augmented_counts(rr, "baseline"),
            "training_parent_count": len({rows[j]["parent"] for j in split["train"]}),
            "test_parent_count": len({r["parent"] for r in rr}), "parent_overlap": 0,
            "formal_G1": False, "product_qualification": False, "new_neural_encoder_calls": 0,
            "model_binding": {"plan_sha256": plan_sha, "snapshot_sha256": p.digest(root / "snapshot.json"),
                "class_order": list(p.CLASSES), "cuts": plan["cuts"], "input_vocabulary_sha256": p.VOCABULARY},
            "private_path": SECRET}
        for name, key in (("model.npz", "model_sha256"), ("PREDICTIONS.npz", "predictions_sha256"),
                          ("TRAIN_WEIGHTS.npz", "train_weights_sha256"), ("ROW_RESULTS.json", "row_results_sha256"),
                          ("FIT_RETURNED.json", "fit_return_sha256")):
            returned[key] = p.digest(folder / name)
        write(folder / "RETURNED.json", returned)
        inventory.append({k: returned[k] for k in ("split", "kind", "model_sha256", "fit")})
        cold.append({"split": split["name"], "rows": len(rr), "max_probability_error": 0.,
                     "max_score_error": 0., "decisions_equal": True, "private_debug": SECRET})
    pr = [primary[i] for i in range(909, 1053)]
    candidate, baseline = augmented_counts(pr, "candidate"), augmented_counts(pr, "baseline")
    checks = p.progress_checks(candidate, baseline)
    write(result / "COMPLETED.json", {"actual_fits": 9, "fits": inventory,
        "oof144_candidate": candidate, "oof144_baseline": baseline, "development_checks": checks,
        "development_progress": all(checks.values()), "automatic_promotion": False,
        "formal_G1": False, "product_qualification": False, "new_TTS_ASR_or_encoder_calls": 0})
    write(result / "COLD_REPLAY.json", {"passed": True, "fits": 0, "pid": 101, "reports": cold})
    return path, result, code


class ProjectionTests(unittest.TestCase):
    def test_complete_failed_development_and_privacy(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build(Path(directory))
            result = p.project(*args)
            encoded = json.dumps(result)
            self.assertNotIn(SECRET, encoded)
            self.assertNotIn("by_parent", encoded)
            self.assertNotIn("/workspace", encoded)
            self.assertNotIn("libfile_", encoded)
            self.assertEqual(result["status"], "DEVELOPMENT_CRITERIA_NOT_MET")
            self.assertEqual(result["execution"]["actual_trained_heads"], 9)
            self.assertEqual(result["execution"]["optimizer_not_converged_heads"], 9)
            self.assertEqual(result["primary_OOF144"]["fixed_R35"]["own_total"], 96)
            self.assertEqual(result["primary_OOF144"]["candidate"]["own_total"], 0)
            self.assertEqual(result["primary_OOF144"]["candidate"]["controls_rejected"], 48)
            self.assertEqual(result["preregistered_readout_diagnostics"]["primary_OOF144"]["joint_fixed_decision_outcomes"]["correct_named_acceptance"]["rejected_named_row"], 96)
            self.assertFalse(result["formal_G1"])

    def test_preregistration_linkage_and_only_allowlisted_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build(Path(directory))
            prereg = {"saved_before_first_fit": True, "plan_sha256": p.digest(args[0]),
                      "archive_sha256": "c" * 64, "archive_bytes": 999, "payload_files": 3,
                      "private_storage_uri": SECRET}
            result = p.project(*args, prereg)
            self.assertEqual(result["evidence"]["preregistration_archive"]["status"], "ROOT_COMMITMENT_ATTACHED")
            self.assertNotIn(SECRET, json.dumps(result))
            prereg["plan_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "PREREGISTRATION_LINKAGE"):
                p.project(*args, prereg)

    def test_missing_cold_or_recorded_stop_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build(Path(directory))
            write(args[1] / "FAILED.json", {"private_error": SECRET})
            with self.assertRaisesRegex(ValueError, "STOPPED_RUN"):
                p.project(*args)
            (args[1] / "FAILED.json").unlink()
            (args[1] / "COLD_REPLAY.json").unlink()
            with self.assertRaises(FileNotFoundError):
                p.project(*args)

    def test_first_return_and_aggregate_tampering_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build(Path(directory))
            target = args[1] / "person-01/RETURNED.json"
            report = p.read(target)
            report["candidate"]["controls_rejected"] += 1
            write(target, report)
            with self.assertRaisesRegex(ValueError, "SAVED_AGGREGATE"):
                p.project(*args)
            report["candidate"]["controls_rejected"] -= 1
            write(target, report)
            (args[1] / "person-01/ROW_RESULTS.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "SAVED_FIRST_RETURN_DIGEST"):
                p.project(*args)

    def test_unknown_engine_cannot_be_published(self):
        rows = [{"truth": "MERO", "engine": SECRET, "candidate": {"raw": "MERO", "prediction": "MERO"}}]
        report = augmented_counts(rows, "candidate")
        with self.assertRaisesRegex(ValueError, "UNREGISTERED_PUBLIC_ENGINE"):
            p.public_counts(report, rows, "candidate")

    def test_inconsistent_optimizer_status_and_raw_labels_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build(Path(directory))
            fit = p.read(args[1] / "person-01/FIT_RETURNED.json")
            fit["converged"] = True
            with self.assertRaisesRegex(ValueError, "CONSISTENT_CONVERGENCE"):
                p.public_fit(fit, 1029)
        bad = [{"truth": "MERO", "candidate": {"prediction": "OTHER", "raw": "OTHER"}}]
        with self.assertRaisesRegex(ValueError, "REGISTERED_RAW_CLASSES"):
            p.counts(bad, "candidate")

    def test_extra_fit_and_false_parent_count_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            args = build(Path(directory))
            complete_path = args[1] / "COMPLETED.json"
            complete = p.read(complete_path)
            complete["fits"].append(complete["fits"][0])
            write(complete_path, complete)
            with self.assertRaisesRegex(ValueError, "EXACT_NINE_RETURNED"):
                p.project(*args)
            complete["fits"].pop()
            write(complete_path, complete)
            returned_path = args[1] / "person-01/RETURNED.json"
            returned = p.read(returned_path)
            returned["training_parent_count"] += 1
            write(returned_path, returned)
            with self.assertRaisesRegex(ValueError, "SAVED_PARENT_COUNTS"):
                p.project(*args)


if __name__ == "__main__":
    unittest.main()
