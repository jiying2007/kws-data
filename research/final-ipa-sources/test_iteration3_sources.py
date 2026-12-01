"""Third independent G1 source contract. No synthesis or private data access."""
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE/"iteration3"))
import study


class ThirdSources(unittest.TestCase):
    def setUp(self):
        self.inventory = study.read(study.HERE/"inventory.json")

    def test_new_families_and_named_encodings(self):
        study.validate(self.inventory)
        self.assertEqual(len(self.inventory["sources"]), 18)
        for role in study.ROLES:
            cells = study.cells(role)
            for left, right in (("VOSEN","VOZEN"),("BOSEN_S","BOSEN_Z")):
                for s, z in zip(cells[left], cells[right], strict=True):
                    self.assertEqual(s.replace("s","z"), z)

    def test_flite_requires_effective_phone_sequence_and_lexical_stress(self):
        import flite_events as flite
        phones = ["p", "ey1", "z", "ax0"]
        parts = [dict(phone=p, stress=s) for p, s in (("pau", None), ("p", "1"), ("ey", "1"),
                                                     ("z", "0"), ("ax", "0"), ("pau", None))]
        flite.check_witness(phones, parts, ["1", "0"])
        for damaged in (parts[:2] + [{"phone":"-", "stress":None}] + parts[2:],
                        [dict(x, stress="0") for x in parts],
                        [dict(x, phone="s") if x["phone"]=="z" else x for x in parts]):
            with self.assertRaisesRegex(ValueError, "native Flite"):
                flite.check_witness(phones, damaged, ["1", "0"])

    def test_history_and_speaker_aliases_rejected(self):
        old = study.read(study.ROOT/"iteration2/inventory.json")["sources"][0]
        leaked = copy.deepcopy(self.inventory)
        leaked["sources"][0] = old
        with self.assertRaisesRegex(ValueError, "aliased"):
            study.validate(leaked)
        speaker = next(r for r in self.inventory["sources"] if r["engine"] == study.ENGINES[2])
        speaker["voice"] = 503
        with self.assertRaisesRegex(ValueError, "Piper"):
            study.validate(self.inventory)

    def test_design_freezes_full_disjoint_roles_before_audio(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root/"history.json"
            study.save(history, ["a"*64])
            registry = root/"protocol.json"
            study.save(registry, dict(schema="kws-acoustic-ipa-protocol-v3",
                                      canonical_scoring="kws-aligned-ipa-protocol-v2",
                                      historical_pcm_count=1, historical_pcm_sha256=study.sha(history)))
            args = SimpleNamespace(private=root, history=history, scorer="1"*64, worker="2"*64,
                                   registry=registry,
                                   registration=root/"registration.json")
            study.register(args)
            reg = study.read(args.registration)
            self.assertEqual(reg["source_files"], study.file_pins())
            used_ids, used_families, used_seeds = set(), set(), set()
            for role in study.ROLES:
                pin = reg["preregistered"][role]
                design = root/role/"design.json"
                rows = study.read(design)["rows"]
                self.assertEqual(study.sha(design), pin["design_sha256"])
                self.assertEqual(len(rows), study.ROWS[role])
                for field, used in (("id",used_ids),("voice_family",used_families),("seed",used_seeds)):
                    ids = {r[field] for r in rows}
                    self.assertTrue(ids.isdisjoint(used))
                    used.update(ids)
                self.assertFalse((root/role/"controls").exists())
            with self.assertRaisesRegex(ValueError, "existing"):
                study.register(args)
            with self.assertRaisesRegex(ValueError, "successful calibrated"):
                study.previous.verify_blind_lock(reg, None, None)


if __name__ == "__main__":
    unittest.main()
