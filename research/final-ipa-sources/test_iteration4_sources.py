"""Check enrollment invariants with public metadata only; these tests synthesize no audio."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("source_study_four", BASE / "iteration4/study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class FourthSourceContracts(unittest.TestCase):
    def test_all_eighteen_parents_exclude_prior_three_designs(self):
        inv = study.inventory()
        self.assertEqual(len(inv["sources"]), 18)
        self.assertEqual(inv["prior_parents"], 54)
        self.assertEqual(study.bindings()["inventory.json"], study.sha(study.HERE / "inventory.json"))

    def test_reusing_parent_with_new_display_name_fails(self):
        original = study.read

        def wrong(file):
            data = original(file)
            if file == study.HERE / "inventory.json":
                data = deepcopy(data)
                row = data["sources"][0]
                row.update(source_parent="cmu-arctic:aew", voice_family="cmu-arctic:aew")
            return data

        with patch.object(study, "read", side_effect=wrong), self.assertRaises(ValueError):
            study.inventory()

    def test_calibration_lexicon_covers_registered_control_strings(self):
        extra = study.read(study.HERE / "open.json")
        words = {**study.flite_events.LEXICON, **extra["flite_additions"]}
        texts = [
            s for s in study.flite_events.PHRASES if s not in ("hey pass two", "tall cats nap")
        ] + extra["flite_phrases"]
        phones = {" ".join(v.rstrip("01") for w in t.split() for v in words[w].split()) for t in texts}
        self.assertEqual(phones, {c[2] for c in study.cells(study.CAL).values()})

    def test_blind_render_requires_positive_bound_calibration_before_synthesis(self):
        with self.assertRaises(ValueError):
            study.verify_blind_lock({}, None, None)

    def test_even_valid_hex_history_needs_complete_precommitted_digest(self):
        with tempfile.TemporaryDirectory() as t:
            file = Path(t) / "list.json"
            file.write_text('["' + "f" * 64 + '"]')
            with self.assertRaises(ValueError):
                study.history(file)


if __name__ == "__main__":
    unittest.main()
