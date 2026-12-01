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


if __name__ == "__main__":
    unittest.main()
