import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from iteration2 import batch


class FreshSources(unittest.TestCase):
    def setUp(self):
        self.sources = batch.read(batch.INVENTORY)
        self.registration = batch.read(batch.HERE / "registration.json")

    def test_immutable_files_and_counts(self):
        batch.validate_sources(self.sources)
        self.assertEqual(batch.source_files(), self.registration["source_files"])
        cohorts = self.registration["preregistered"]
        self.assertEqual({r: cohorts[r]["planned"] for r in cohorts}, batch.ROWS)
        old = batch.read(batch.HERE.parent / "registration.json")
        old_hashes = {role["design_sha256"] for role in old["preregistered"].values()}
        self.assertFalse({r["design_sha256"] for r in cohorts.values()} & old_hashes)
        self.assertEqual(len({r["design_sha256"] for r in cohorts.values()}), 2)

    def test_previous_unopened_parent_excluded(self):
        row = self.sources["sources"][0]
        prior = batch.read(batch.HERE.parent / "inventory.json")["sources"]
        row["voice_family"] = row["source_parent"] = next(r["source_parent"] for r in prior if r["role"] == batch.ROLES[1])
        with self.assertRaisesRegex(ValueError, "fresh unblended"):
            batch.validate_sources(self.sources)

    def test_piper_indices_and_ancestry_agree(self):
        row = next(r for r in self.sources["sources"] if r["engine"] == "piper-libritts-high")
        row["voice"] = 500
        with self.assertRaisesRegex(ValueError, "Piper speaker alias or exposure"):
            batch.validate_sources(self.sources)

    def test_blind_needs_positive_bound_lock(self):
        with self.assertRaisesRegex(ValueError, "requires successful"):
            batch.verify_blind_lock(self.registration, None, None)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            batch.save(directory / "CALIBRATION.json", {"passed":False})
            batch.save(directory / "THRESHOLDS.json", {})
            with self.assertRaisesRegex(ValueError, "evidence binding"):
                batch.verify_blind_lock(self.registration, directory, batch.canonical_hash({}))

    def test_published_blind_counts_and_decision(self):
        release = batch.read(batch.HERE / "blind-result.json")
        gate = release["gate"]
        lock = batch.read(batch.HERE / "calibration-lock.json")
        self.assertEqual(release["gate_canonical_sha256"], batch.canonical_hash(gate))
        self.assertEqual(gate["thresholds_sha256"], lock["canonical_threshold_lock_sha256"])
        self.assertEqual(gate["source_registration_sha256"], batch.sha(batch.HERE / "registration.json"))
        self.assertEqual(gate["design_sha256"], self.registration["preregistered"][batch.ROLES[1]]["design_sha256"])
        self.assertEqual((gate["planned_rows"], gate["receipt_count"], gate["missing"]), (144, 576, 0))
        self.assertEqual(len(gate["condition_denominators"]), 12)
        self.assertEqual(set(gate["condition_denominators"].values()), {12})
        self.assertEqual(sum(gate["decisions"].values()), 144)
        self.assertEqual(set(gate["target_non_target_denominator"].values()), {132})
        counts = gate["counts"]
        engines = list(counts["by_engine"].values())
        self.assertEqual(len(engines), 2)
        self.assertEqual(len(counts["own_supported"]), 8)
        for cell, total in counts["own_supported"].items():
            self.assertEqual(total, sum(engine[cell] for engine in engines))
        expected = (min(counts["own_supported"].values()) >= 10
                    and all(min(engine.values()) >= 4 for engine in engines)
                    and not any(counts["target_false_accepts"].values()))
        self.assertEqual(gate["passed"], expected)
        overall = release["overall"]
        diagnostic = release["postgate_readback"]["by_engine"].values()
        for name in ("accepted_correct_named","accepted_wrong_named","prefix_check_failed",
                     "both_checks_failed","critical_check_failed","strict_top1_correct","unknown","other"):
            self.assertEqual(overall[name], sum(e[name] for e in diagnostic))
        self.assertEqual(overall["accepted_correct_named"], sum(counts["own_supported"].values()))
        self.assertEqual(overall["unknown"], gate["decisions"]["UNKNOWN"])
        self.assertEqual(overall["other"], gate["decisions"]["OTHER"])
        self.assertEqual(set(release["downstream_calls"].values()), {0})
        self.assertFalse(release["training_authority"])


if __name__ == "__main__":
    unittest.main()
