"""Cold tests of secondary source custody without creating or rendering a cohort."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("secondary_g1_source", HERE / "study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class SecondarySourceReadiness(unittest.TestCase):
    def test_prior_four_rosters_and_exact_engine_split(self):
        rows = study.inventory()["sources"]
        for role, shape in study.SHAPE.items():
            groups = study.Counter(row["engine"] for row in rows if row["role"] == role)
            self.assertEqual(groups, shape)
        self.assertEqual(len(rows), 18)
        self.assertEqual(study.bindings()["inventory.json"], study.sha(HERE / "inventory.json"))

    def test_calibration_flite_words_cover_every_preregistered_phone_sequence(self):
        additions = study.read(HERE / "open.json")
        lexicon = {**study.flite_events.LEXICON, **additions["flite_additions"]}
        phrases = [p for p in study.flite_events.PHRASES if p not in ("hey pass two", "tall cats nap")]
        phrases.extend(additions["flite_phrases"])
        actual = {
            " ".join(phone.rstrip("01") for word in phrase.split() for phone in lexicon[word].split())
            for phrase in phrases
        }
        self.assertEqual(actual, {cell[2] for cell in study.cells(study.CAL).values()})

    def test_history_requires_exact_6906_plus_the_registered_36(self):
        from hashlib import sha256
        import json

        baseline = [format(i, "064x") for i in range(6906)]
        challenge_ids = [format(i, "032x") for i in range(36)]
        extra = [format(i, "064x") for i in range(6906, 6942)]
        rows = [
            {"id": ident, "samples": 100, "wav_sha256": "f" * 64, "pcm_sha256": pcm}
            for ident, pcm in zip(challenge_ids, extra)
        ]
        manifest = {"schema": 1, "sample_rate": 16000, "rows": rows}
        pin = sha256(json.dumps(challenge_ids, separators=(",", ":")).encode()).hexdigest()
        valid = baseline + extra

        def check(manifest_input, full):
            with patch.object(study, "sha", return_value=study.EXPOSURE_BASELINE), patch.object(
                study, "CHALLENGE_ID_SET", pin
            ), patch.object(study, "read", side_effect=[baseline, manifest_input, full]):
                return study.history(Path("extended"), Path("baseline"), Path("anonymous36"))

        self.assertEqual(len(check(manifest, valid)), 6942)
        with self.assertRaises(ValueError):
            check(manifest, valid[1:] + [format(7000, "064x")])
        with self.assertRaises(ValueError):
            check({**manifest, "rows": [*rows[:-1], rows[0]]}, valid)
        with self.assertRaises(ValueError):
            check({**manifest, "rows": [*rows[:-1], {**rows[-1], "pcm_sha256": baseline[0]}]}, valid)

    def test_blind_cannot_process_without_fresh_positive_calibration(self):
        with self.assertRaises(ValueError):
            study.verify_blind_lock({}, None, None)


if __name__ == "__main__":
    unittest.main()
