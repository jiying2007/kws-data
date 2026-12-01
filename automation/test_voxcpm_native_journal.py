"""Behavioral fixtures for the acquisition ABI. No model returns or gate evidence."""
from contextlib import ExitStack
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

import voxcpm_native_journal as j


def wavefile(value, rate=44100):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<h", value) * 4800)
    return b.getvalue()


def save(path, obj):
    data = json.dumps(obj, sort_keys=True).encode()
    path.write_bytes(data)
    return j.sha(data)


def tokens(text):
    return list(text.encode())


def mock_mother(root, name, family, label, arm, runtime, seed, donor, value):
    if label in j.NAMES:
        spelling, phones = j.NAMES[label]
        txt = f"Hey {spelling}." if arm == "spelling" else f"{{HH EY1}} {{{phones}}}."
    else:
        txt = label
    m = {"input_text": txt, "prompt_text": "P", "seed": seed, "voice_family": family,
         "reference_wav_sha256": j.sha(donor), "prompt_pcm_sha256": j.sha(j.pcm16(donor)[1]),
         "target_ids": tokens(txt), "conditioning_ids": tokens("P" + txt) + [101]}
    wav = wavefile(value)
    pcm = j.pcm16(wav)[1]
    d = {"generated_frames": 3, "max_frames": 6 * len(tokens(txt)) + 10, "reached_frame_limit": False,
         "seed": seed, "stop_ignored": False, "stop_step": 2, "target_tokens": len(tokens(txt))}
    record = {k: runtime[k] for k in ("binary_sha256", "gguf_sha256", "backend", "cfg_value",
                                      "threads", "inference_timesteps")}
    record.update({"schema": "voxcpm-native-acquisition-v1", "decode": d, "target_ids": m["target_ids"],
                   "conditioning_ids": m["conditioning_ids"], "effective_text_sha256": j.sha(txt.encode()),
                   "prompt_text_sha256": j.sha(b"P"), "prompt_pcm_sha256": m["prompt_pcm_sha256"],
                   "mother_wav_sha256": j.sha(wav), "mother_pcm_sha256": j.sha(pcm),
                   "samples": len(pcm) // 2, "rate": 44100, "channels": 1})
    stderr = ("V7_DECODE " + json.dumps(d) + "\nV7_NATIVE " + json.dumps(record) + "\n").encode()
    folder = root / "mothers" / name
    folder.mkdir(parents=True)
    (folder / "mother.wav").write_bytes(wav)
    (folder / "stderr").write_bytes(stderr)
    return m, j.verify_mother(m, runtime, tokens, donor, stderr, wav), record


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        runtime = {"binary_sha256": "1"*64, "gguf_sha256": "2"*64, "backend": "cpu", "cfg_value": 2.0,
                   "threads": 4, "inference_timesteps": 10, "ffmpeg_sha256": "3"*64,
                   "input_patch_sha256": j.sha(j.regular(j.PROBE / "research-input.patch")),
                   "acquisition_patch_sha256": j.sha(j.regular(j.PROBE / "native-acquisition.patch"))}
        (self.root / "references").mkdir()
        self.plan = {"schema": "voxcpm-native-plan-v1", "role": "voxcpm_targets", "batch_id": "fixture",
                     "design_sha256": "0"*64, "runtime": runtime, "mothers": {}, "rows": {}, "sources": {}}
        self.seal = {"schema": "voxcpm-native-seal-v1", "mothers": {}, "rows": {}}
        self.design = {"batch_id": "fixture", "role": "voxcpm_targets", "rows": []}
        self.observed = {}
        self.registration = {"preregistered": {"voxcpm_targets": {"batch_id": "fixture", "design_sha256": "0"*64}},
                             "native_acquisitions": {"voxcpm_targets": {}}}
        for f in range(2):
            family = str(f)
            donor = wavefile(600 + f)
            (self.root / "references" / (j.sha(donor) + ".wav")).write_bytes(donor)
            self.plan["sources"][family] = {"origin": "synthetic", "rights_ref": "fixture", "wav_sha256": j.sha(donor),
                                            "pcm_sha256": j.sha(j.pcm16(donor)[1]), "engine_package_sha256": "f"*64}
            for label in ("MERO", "VOSEN"):
                for arm in ("spelling", "explicit"):
                    count = len(self.observed) + 1
                    parent, row = f"{count:032x}", f"{count + 100:032x}"
                    m, witness, _ = mock_mother(self.root, parent, family, label, arm, runtime, 7, donor, 900 + count)
                    self.plan["mothers"][parent] = m
                    self.seal["mothers"][parent] = witness
                    self.plan["rows"][row] = {"parent_id": parent, "speed": "normal"}
                    self.design["rows"].append({**m, "id": row, "parent_id": parent, "arm": arm,
                                                "speed": "normal", "condition_id": label})
                    digest = witness["mother_pcm_sha256"]
                    self.seal["rows"][row] = {"samples": 4800, "pcm_sha256": digest, "active_samples": [0, 4800]}
                    self.observed[row] = digest
        self.stack.enter_context(patch.object(j, "original_encoder", return_value=tokens))
        self.process = self.stack.enter_context(patch.object(j, "postprocess", side_effect=lambda wav, *args: j.pcm16(wav)[1]))
        self.stack.enter_context(patch.object(j.shutil, "which", return_value="/fixture"))
        self.anchor()

    def anchor(self):
        pin = save(self.root / "PLAN.json", self.plan)
        self.registration["preregistered"]["voxcpm_targets"]["native_plan_sha256"] = pin
        self.seal["plan_sha256"] = pin
        self.registration["native_acquisitions"]["voxcpm_targets"]["seal_sha256"] = save(self.root / "SEALED.json", self.seal)

    def verify(self):
        return j.verify_batch(self.root, self.design, self.observed, self.registration)

    def test_exact_role_and_count(self):
        self.assertEqual(self.verify()["mothers"], 8)
        self.assertEqual(self.verify()["rows"], 8)
        self.design["role"] = "technical-neutral"
        with self.assertRaises(ValueError):
            self.verify()

    def test_offline_custody_handoff_matches_release_replay(self):
        dest = self.root / "handoff"
        result = j.seal_returned(self.root, self.seal["plan_sha256"], "0" * 64, dest)
        self.assertEqual(j.parse((dest / "SEALED.json").read_bytes()), self.seal)
        observed = j.parse((dest / "controls/blind/manifest.json").read_bytes())
        self.assertEqual({r["id"]: r["pcm_sha256"] for r in observed["rows"]}, self.observed)
        for row in observed["rows"]:
            wav = (dest / "controls/blind" / (row["id"] + ".wav")).read_bytes()
            self.assertEqual((j.sha(wav), j.sha(j.pcm16(wav)[1])), (row["wav_sha256"], row["pcm_sha256"]))
        self.registration["native_acquisitions"]["voxcpm_targets"]["seal_sha256"] = result["seal_sha256"]
        (self.root / "SEALED.json").write_bytes((dest / "SEALED.json").read_bytes())
        self.assertEqual(self.verify()["rows"], 8)

    def test_complete_formal_provenance(self):
        def convert(wav, speed, *args):
            n = {"slow": 8200, "normal": 8000, "fast": 7800}[speed]
            return j.pcm16(wav)[1][:2] * n
        self.process.side_effect = convert
        self.observed.clear()
        self.plan.update({"role": "formal96", "mothers": {}, "rows": {}, "sources": {}})
        self.design.update({"role": "formal96", "rows": []})
        self.seal.update({"rows": {}, "mothers": {}})
        for family in range(8):
            name = str(family)
            donor = wavefile(700 + family)
            (self.root / "references" / (j.sha(donor) + ".wav")).write_bytes(donor)
            split = "train" if family < 6 else "development"
            group = "test-group-" + name
            self.plan["sources"][name] = {"role": split, "source_group_id": group, "origin": "synthetic", "rights_ref": "fixture",
                                         "wav_sha256": j.sha(donor), "pcm_sha256": j.sha(j.pcm16(donor)[1]),
                                         "engine_package_sha256": "a" * 64}
            roster = [("MERO", ("slow","fast")), ("MERO", ("normal",)), ("VOSEN", ("slow","fast")),
                      ("VOSEN", ("normal",)), *((n, ("normal",)) for n in
                      ("BOSEN_S", "BOSEN_Z", "NERO", "MEMO", "Hello there.", "Good morning."))]
            for label, speeds in roster:
                n = len(self.plan["mothers"]) + 1000
                parent = f"{n:032x}"
                arm = "explicit" if label in j.NAMES else "plain"
                mother, witness, _ = mock_mother(self.root, parent, name, label, arm, self.plan["runtime"], n, donor, 950 + n)
                self.plan["mothers"][parent] = mother
                self.seal["mothers"][parent] = witness
                wav = (self.root / "mothers" / parent / "mother.wav").read_bytes()
                for speed in speeds:
                    i = f"{len(self.observed) + 3000:032x}"
                    self.plan["rows"][i] = {"parent_id": parent, "speed": speed}
                    self.design["rows"].append({**mother, "source_group_id": group, "role": split, "arm": arm,
                                                "parent_id": parent, "id": i, "speed": speed,
                                                "condition_id": label if label in j.NAMES else "OPEN_PLAIN"})
                    pcm = convert(wav, speed)
                    self.observed[i] = j.sha(pcm)
                    self.seal["rows"][i] = {"pcm_sha256": j.sha(pcm), "samples": len(pcm)//2, "active_samples": j.active_span(pcm)}
        self.anchor()
        for field in ("preregistered", "native_acquisitions"):
            self.registration[field]["formal96"] = self.registration[field].pop("voxcpm_targets")
        binding = self.verify()
        self.assertEqual((binding["mothers"], binding["rows"]), (80, 96))
        projected = j.formal_sources(self.root, binding)
        for row in self.design["rows"]:
            item = projected[row["id"]]
            for field in ("role","speed","voice_family","source_group_id","parent_id"):
                self.assertEqual(item[field], row[field])
            w = self.seal["mothers"][row["parent_id"]]
            self.assertEqual(item["mother_wav_sha256"], w["mother_wav_sha256"])
            self.assertEqual(item["reference_pcm_sha256"], row["prompt_pcm_sha256"])
            self.assertEqual(item["engine_package_sha256"], "a"*64)
            self.assertEqual(item["input_text_sha256"], j.sha(row["input_text"].encode()))
        self.design["rows"][-1]["role"] = "train"
        with self.assertRaisesRegex(ValueError, "formal source group"):
            self.verify()

    def test_actual_native_operands(self):
        log = next((self.root / "mothers").glob("*/stderr"))
        saved = log.read_bytes()
        record = j.native_record(saved)
        for key, invalid in (("target_ids", list(reversed(record["target_ids"]))),
                             ("conditioning_ids", list(reversed(record["conditioning_ids"]))),
                             ("prompt_pcm_sha256", "0"*64), ("gguf_sha256", "4"*64),
                             ("mother_pcm_sha256", "5"*64), ("threads", 100)):
            with self.subTest(key=key):
                bad = {**record, key: invalid}
                data = saved.split(b"V7_NATIVE ")[0] + b"V7_NATIVE " + json.dumps(bad).encode()
                log.write_bytes(data)
                with self.assertRaises(ValueError):
                    self.verify()
        log.write_bytes(saved + saved)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.verify()
        log.write_bytes(saved.split(b"V7_NATIVE ")[0])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.verify()

    def test_digest_replay_seed_mother_and_intent(self):
        self.plan["mothers"][next(iter(self.plan["mothers"]))]["seed"] += 1
        save(self.root / "PLAN.json", self.plan)
        with self.assertRaisesRegex(ValueError, "custody"):
            self.verify()
        self.anchor()
        with self.assertRaisesRegex(ValueError, "seed"):
            self.verify()
        self.plan["mothers"][next(iter(self.plan["mothers"]))]["seed"] -= 1
        self.anchor()
        a, b = self.design["rows"][:2]
        a["parent_id"] = b["parent_id"]
        with self.assertRaisesRegex(ValueError, "mother changed"):
            self.verify()

    def test_swapped_pcm_different_donor_stale_seal(self):
        a, b = list(self.observed)[:2]
        self.observed[a], self.observed[b] = self.observed[b], self.observed[a]
        with self.assertRaisesRegex(ValueError, "observed capture"):
            self.verify()
        self.observed[a], self.observed[b] = self.observed[b], self.observed[a]
        refs = list((self.root / "references").iterdir())
        refs[0].write_bytes(refs[1].read_bytes())
        with self.assertRaisesRegex(ValueError, "clone operands"):
            self.verify()
        self.seal["mothers"].clear()
        save(self.root / "SEALED.json", self.seal)
        with self.assertRaisesRegex(ValueError, "custody"):
            self.verify()


class ReleaseBindingTests(unittest.TestCase):
    def test_authoritative_gate_hash_and_formal_evidence(self):
        import final_ipa_release as release
        for role in j.MOTHERS:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as td:
                out = Path(td) / "released"
                observed = {"a" * 32: "b" * 64}
                binding = {"schema": "voxcpm-native-binding-v1", "batch_id": "fixture", "role": role,
                           "mothers": j.MOTHERS[role], "rows": j.ROWS[role], "gguf_sha256": "c" * 64,
                           "plan_sha256": "d" * 64, "seal_sha256": "e" * 64}
                def emit(argv):
                    stage = Path(argv[-1])
                    stage.mkdir()
                    release.evaluator.write(stage / "FINAL_IPA_EVIDENCE.json", {
                        "role": role, "batch_id": "fixture",
                        "rows": [{"id": i, "pcm_sha256": sha} for i, sha in observed.items()]})
                    if role != "formal96":
                        release.evaluator.write(stage / "GATE.json", {"passed": False, "evidence_sha256": "old"})
                    return 2 if role != "formal96" else 0
                with patch.object(release.evaluator, "main", side_effect=emit):
                    root = Path(td) / "intake"
                    root.mkdir()
                    binding["plan_sha256"] = save(root / "PLAN.json", {"fixture": 1})
                    binding["seal_sha256"] = save(root / "SEALED.json", {"fixture": 2})
                    projection = {i: {"parent_id": "f" * 32} for i in observed}
                    with patch.object(j, "formal_sources", return_value=projection):
                        status = release.release_acquisition([], out, {"role": role}, observed, binding, root)
                evidence = release.evaluator.read(out / "FINAL_IPA_EVIDENCE.json")
                self.assertEqual(evidence["native_acquisition"], binding)
                if role == "formal96":
                    for name in ("PLAN.json","SEALED.json"):
                        self.assertEqual((out / "native/formal96" / name).read_bytes(), (root / name).read_bytes())
                    self.assertEqual(evidence["rows"][0]["native_source"], projection["a" * 32])
                    self.assertEqual(evidence["rows_sha256"], release.score.object_hash(evidence["rows"]))
                    self.assertEqual(status, 0)
                    self.assertFalse((out / "GATE.json").exists())
                else:
                    self.assertEqual(status, 2)
                    gate = release.evaluator.read(out / "GATE.json")
                    self.assertEqual(gate["native_acquisition"], binding)
                    self.assertFalse(gate["passed"])
                    self.assertEqual(gate["evidence_sha256"], release.score.object_hash(evidence))


if __name__ == "__main__":
    unittest.main()
