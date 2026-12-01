"""Cold tests of sixth source custody without creating or rendering a cohort."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sixth_g1_source", HERE / "study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class SixthSourceReadiness(unittest.TestCase):
    def test_signed_sixth_protocol_names_its_prior_exposure_and_challenge(self):
        pin = "a" * 64
        protocol = dict(worker_sha256=pin, prior_exposure_sha256=study.EXPOSURE_BASELINE,
                        prior_exposure_count=8154, development_challenge_design_sha256=study.CHALLENGE_DESIGN,
                        development_challenge_ids_sha256=study.CHALLENGE_ID_SET)
        study.verify_registry(protocol, study.EXPOSURE_BASELINE, pin, "b"*64)
        for key in protocol:
            with self.assertRaises(ValueError):
                study.verify_registry({**protocol, key: None}, study.EXPOSURE_BASELINE, pin, "b"*64)

    def test_prior_five_rosters_and_exact_engine_split(self):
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

    def test_history_requires_exact_8154_plus_the_registered_36(self):
        from hashlib import sha256
        import json

        baseline = [format(i, "064x") for i in range(8154)]
        challenge_ids = [format(i, "032x") for i in range(36)]
        extra = [format(i, "064x") for i in range(8154, 8190)]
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

        self.assertEqual(len(check(manifest, valid)), 8190)
        with self.assertRaises(ValueError):
            check(manifest, valid[1:] + [format(8400, "064x")])
        with self.assertRaises(ValueError):
            check({**manifest, "rows": [*rows[:-1], rows[0]]}, valid)
        with self.assertRaises(ValueError):
            check({**manifest, "rows": [*rows[:-1], {**rows[-1], "pcm_sha256": baseline[0]}]}, valid)

    def test_real_sixth_lock_contract_without_duplicate_batch_id_field(self):
        import tempfile
        import json

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "controls/blind").mkdir(parents=True)
            rows = [{"id": f"{i:032x}", "pcm_sha256": f"{i:064x}"} for i in range(72)]
            batch = "g1-sixth-calibration"
            study.save(root / "design.json", {"role": study.CAL, "batch_id": batch, "rows": rows})
            study.save(root / "controls/blind/manifest.json", {"rows": rows})
            design = study.sha(root / "design.json")
            pins = dict(scorer_sha256="a"*64, protocol_sha256="b"*64, worker_sha256="c"*64)
            reg = dict(**pins, historical_pcm_sha256="d"*64, preregistered={
                study.CAL: dict(design_sha256=design, planned=72, batch_id=batch)})
            evidence = dict(**pins, counts={}, anonymous_sha256="e"*64, receipt_set_sha256="f"*64)
            lock = dict(**evidence, schema="kws-sixth-calibration-v1", scorer="a"*64,
                        historical_pcm_sha256="d"*64, calibration_design_sha256=design,
                        ids=[r["id"] for r in rows], pcm=[r["pcm_sha256"] for r in rows],
                        thresholds={str(i): 0 for i in range(8)})
            cal = dict(**evidence, schema="kws-composite-calibration-v6", passed=True, role=study.CAL,
                       batch_id=batch, planned_rows=72, receipt_count=288, design_sha256=design)
            study.save(root / "THRESHOLDS.json", lock)
            pin = study.canonical_hash(lock)
            (root / "CALIBRATION.json").write_text(json.dumps(cal))
            self.assertEqual(study.verify_blind_lock(reg, root, pin, root), set(lock["pcm"]))
            for key, value in [("batch_id", "wrong"), ("receipt_set_sha256", "0"*64),
                               ("anonymous_sha256", "1"*64), ("receipt_count", 284), ("passed", False)]:
                (root / "CALIBRATION.json").write_text(json.dumps({**cal, key:value}))
                with self.assertRaises(ValueError):
                    study.verify_blind_lock(reg, root, pin, root)
            (root / "CALIBRATION.json").write_text(json.dumps(cal))
            for changes in [{"calibration_design_sha256": "0"*64}, {"ids": lock["ids"][:-1]},
                            {"pcm": lock["pcm"][::-1]}, {"thresholds": None}]:
                changed = {**lock, **changes}
                (root / "THRESHOLDS.json").write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    study.verify_blind_lock(reg, root, study.canonical_hash(changed), root)

    def test_blind_cannot_process_without_fresh_positive_calibration(self):
        with self.assertRaises(ValueError):
            study.verify_blind_lock({}, None, None)


if __name__ == "__main__":
    unittest.main()
