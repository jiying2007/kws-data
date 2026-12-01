"""Functional fixtures; no model, generated speech, or study result is asserted."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import wave
from unittest.mock import patch
import itertools
import unittest

import numpy as np

import final_ipa_release as release
import final_ipa_evaluate as ev
import final_ipa_score as s


OPEN = {"OPEN_HEY": ["heɪkæt"], "OPEN_PLAIN": ["kæt"], "HEY": ["heɪ"],
        "PARTIAL": ["heɪmɛ", "heɪvoʊ"]}
LABELS = [""] + sorted(set("".join(s.P["phones"].values()) + "kæt"))


def logits(phones, labels=LABELS):
    path = [labels.index(c) for c in phones for _ in range(2)]
    x = np.full((len(path), len(labels)), -15.0)
    x[np.arange(len(path)), path] = 15
    return x


def fixture(role):
    per_engine = 3 if role == "scorer_calibration" else 6
    rows = []
    for e, v, c in itertools.product(range(2), range(per_engine), (*s.NAMED, *s.OPEN)):
        row = {"engine": f"engine{e}", "voice_family": f"{e}/{v}", "id": f"{len(rows):032x}",
               "condition_id": c}
        if c == "PARTIAL":
            row.update(partial_family=s.TARGETS[(e * per_engine + v) % 2], truncation="named vowel boundary")
        rows.append(row)
    d = {"schema": "kws-final-ipa-design-v1", "role": role, "batch_id": role,
         "protocol_sha256": s.file_hash(s.REGISTRY), "rows": rows, "open_phones": OPEN}
    ev.validated_design(d)
    return d


class FinalAcousticTests(unittest.TestCase):
    def test_named_classes_open_and_unknown(self):
        for k, word in s.P["phones"].items():
            f = s.acoustic_features(logits(word), LABELS, OPEN)
            self.assertEqual(s.decide(f, s.grid()[0]), (k, None))
            self.assertTrue(0 <= f["unlisted_mass"] <= 1)
        for k, variants in OPEN.items():
            self.assertEqual(s.decide(s.acoustic_features(logits(variants[0]), LABELS, OPEN),
                                      s.grid()[0]), ("OTHER", k))
        self.assertEqual(s.decide(s.acoustic_features(logits("k"), LABELS, OPEN), s.grid()[0]),
                         ("UNKNOWN", None))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            s.acoustic_features(logits("k"), LABELS, {**OPEN, "HEY": ["heɪmɛɹoʊ"]})

    def test_local_gate_and_conflict(self):
        f = s.acoustic_features(logits("heɪboʊzən"), LABELS, OPEN)
        self.assertEqual(s.decide(dict(f, key=0), s.grid()[0]), ("UNKNOWN", None))
        self.assertEqual(s.decide(dict(f, open_id="OPEN_HEY"), s.grid()[0]), ("UNKNOWN", None))

    def test_all_alignments_including_aliases_and_segmentation(self):
        self.assertGreater(s.ctc.exhaustive_tests(), 50)

    def test_calibration_and_blind_gates(self):
        cal = fixture("scorer_calibration")
        features = {k: s.acoustic_features(logits(v), LABELS, OPEN) for k, v in s.P["phones"].items()}
        features.update({k: s.acoustic_features(logits(v[0]), LABELS, OPEN) for k, v in OPEN.items()})
        ff = [features[r["condition_id"]] for r in cal["rows"]]
        self.assertEqual(s.fit_grid(cal, ff)[0], s.grid()[0])
        self.assertIsNone(s.fit_grid(cal, [features["MERO"]] * 72)[0])
        self.assertIsNone(s.fit_grid(cal, [dict(f, key=0) for f in ff])[0])
        d = fixture("scorer_blind")
        rows = [{"condition_id": r["condition_id"], "acoustic_id": r["condition_id"]
                 if r["condition_id"] in s.NAMED else "OTHER"} for r in d["rows"]]
        evidence = dict(role=d["role"], batch_id=d["batch_id"], protocol_sha256=d["protocol_sha256"],
                        scorer_sha256="a"*64, thresholds_sha256="b"*64, rows=rows)
        self.assertTrue(ev.gates(d, evidence, "c"*64)["passed"])
        rows[-1]["acoustic_id"] = "MERO"
        gate = ev.gates(d, evidence, "c"*64)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["counts"]["target_false_accepts"]["MERO"], 1)
        self.assertNotIn("rows", gate)
        rows[-1]["acoustic_id"] = "UNKNOWN"
        for r in [r for r in rows[:72] if r["condition_id"] == "BOSEN_Z"][:3]:
            r["acoustic_id"] = "UNKNOWN"
        self.assertFalse(ev.gates(d, evidence, "c"*64)["passed"])

    def test_design_fail_closed(self):
        d = fixture("scorer_calibration")
        for key, value in (("role", "scorer_blind"), ("protocol_sha256", "0"*64), ("schema", "old")):
            with self.assertRaises(ValueError):
                ev.validated_design(dict(d, **{key: value}))
        for key, value in (("id", d["rows"][1]["id"]), ("voice_family", "0/1"),
                           ("condition_id", "HELLO"), ("condition_id", "HEY")):
            changed = copy.deepcopy(d)
            changed["rows"][0][key] = value
            with self.assertRaises(ValueError):
                ev.validated_design(changed)
        for row in d["rows"]:
            if row["condition_id"] == "PARTIAL":
                row["partial_family"] = "MERO"
        with self.assertRaisesRegex(ValueError, "balanced"):
            ev.validated_design(d)


class NativeReadbackTests(unittest.TestCase):
    def test_native_worker_preserves_empty_phonemes(self):
        builder = s.HERE.parent / "research/synthetic-controls-v7/build_blind.py"
        spec = importlib.util.spec_from_file_location("builder", builder)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        with tempfile.TemporaryDirectory() as temp:
            worker = Path(temp) / "worker"
            m.build(worker)
            spec = importlib.util.spec_from_file_location("phones", worker / "native_phone.py")
            native = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(native)
            self.assertEqual(native.ctc_tokens([0, 0, 1, 0], {"blank": 0, "special": 1}, {0, 1}), [])
            with self.assertRaises(ValueError):
                native.ctc_tokens([], {"blank": 0}, {0})

    def test_full_production_readback_and_tamper(self):
        # Preflight, hashes, waveform binding, frame argmax and aggregation run
        # as in production. Toy vocabulary and logits avoid downloading models.
        d = fixture("scorer_calibration")
        tokens = ["blank", "bos", "eos", "unk", *LABELS[1:]]
        labels = ["", "", "", "", *LABELS[1:]]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design = root / "enrollment.json"
            ev.write(design, d)
            blind = root / "controls/blind"
            blind.mkdir(parents=True)
            sources = []
            for n, row in enumerate(d["rows"]):
                i = row["id"]
                pcm = n.to_bytes(2, "little") * 6400
                with wave.open(str(blind / (i + ".wav")), "wb") as w:
                    w.setparams((1, 2, 16000, 0, "NONE", ""))
                    w.writeframes(pcm)
                sources.append({"id": i, "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                                "samples": 6400, "wav_sha256": s.file_hash(blind / (i + ".wav"))})
            manifest = blind / "manifest.json"
            ev.write(manifest, {"rows": sources})
            for provider in s.P["observers"]:
                od = root / "observations" / provider
                od.mkdir(parents=True)
                ev.write(od / "preflight.json", {"provider": provider, "manifest": s.file_hash(manifest),
                         "rows": 72, "network_connect_denied": True, "training": False,
                         "identity": ev.observer.identity(provider), "worker_files": ev.expected_worker(),
                         "runtime_lock": s.file_hash(s.HERE / "runtime-locks" / f"voxcpm-{provider}.txt")})
                ev.write(od / "model-lock.json", {"fixture_only": True})
                seals = []
                for r, src in zip(d["rows"], sources, strict=True):
                    i, pcm = r["id"], src["pcm_sha256"]
                    ev.write(od / (i + ".started.json"), {"input": pcm, "attempts": 1})
                    ev.write(od / (i + ".returned.json"), {"input": pcm, "native_return": True})
                    capture = {"input": pcm}
                    if provider == "phoneme":
                        word = s.P["phones"].get(r["condition_id"]) or OPEN[r["condition_id"]][0]
                        scores = logits(word, labels).astype("<f4")
                        data = od / (i + ".f32")
                        data.write_bytes(scores.tobytes())
                        frames = scores.argmax(axis=1).tolist()
                        capture.update(frame_ids=frames, logits_sha256=s.file_hash(data),
                                       tokens=[tokens[t] for t, _ in itertools.groupby(frames) if t >= 4])
                    else:
                        capture["transcript"] = ""
                    cfile = od / (i + ".capture.json")
                    ev.write(cfile, capture)
                    seals.append({"id": i, "input": pcm, "capture": s.file_hash(cfile)})
                ev.write(od / "sealed.json", {"rows": seals})
            cli = ["--run", str(root), "--design", str(design), "--design-sha256", s.file_hash(design)]
            with patch.object(s, "vocabulary", return_value=(tokens, labels)):
                out = root / "out"
                self.assertEqual(ev.main(cli + ["--output", str(out)]), 0)
                summary = json.loads((out / "CALIBRATION.json").read_bytes())
                self.assertEqual((summary["planned_rows"], summary["receipt_count"]), (72, 288))
                self.assertEqual(summary["counts"]["grid_combinations"], 48)
                ev_require = json.loads((out / "FINAL_IPA_EVIDENCE.json").read_bytes())
                self.assertEqual(ev_require["thresholds_sha256"], s.object_hash(ev.read(out / "THRESHOLDS.json")))
                self.assertEqual(ev_require["rows_sha256"], s.object_hash(ev_require["rows"]))
                # Score existing intact captures with an impossible calibration set to exercise the halt.
                with patch.object(s, "fit_grid", return_value=(None, {})):
                    stopped = root / "stopped"
                    self.assertEqual(ev.main(cli + ["--output", str(stopped)]), 2)
                    self.assertFalse((stopped / "THRESHOLDS.json").exists())
                    self.assertFalse(ev.read(stopped / "CALIBRATION.json")["passed"])
                with self.assertRaisesRegex(ValueError, "design hash"):
                    ev.main(cli[:-1] + ["0" * 64, "--output", str(root / "wrongpin")])
                capture = root / "observations/qwen" / (d["rows"][0]["id"] + ".capture.json")
                capture.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "native receipt"):
                    ev.main(cli + ["--output", str(root / "rejected")])


class ProductionReleaseTests(unittest.TestCase):
    def test_current_failed_registration_rejects_reserved_blind_without_opening(self):
        registered = ev.read(release.SOURCES)
        self.assertEqual(s.file_hash(release.SOURCES), release.SOURCES_SHA)
        pin = registered["preregistered"]["scorer_blind"]["design_sha256"]
        with patch.object(ev, "read_native", side_effect=AssertionError("opened reserved material")):
            with self.assertRaisesRegex(ValueError, "stopped before G1 blind"):
                release.main(["--design-sha256", pin])

    def test_different_registration_checks_calibration_and_real_worker(self):
        src = ev.read(release.SOURCES)
        prior = src["preregistered"]["scorer_calibration"]
        prior["design_sha256"] = "c" * 64
        pin = src["preregistered"]["scorer_blind"]["design_sha256"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "new-study.json"
            ev.write(path, src)
            args = ["--source-registration", str(path), "--source-registration-sha256",
                    s.file_hash(path), "--design-sha256", pin]
            with self.assertRaisesRegex(ValueError, "sealed calibration and registered threshold"):
                release.main(args)
            src["worker_sha256"] = "a" * 64
            path.unlink()
            ev.write(path, src)
            args[3] = s.file_hash(path)
            with self.assertRaisesRegex(ValueError, "scorer/worker bundle"):
                release.main(args)

    def test_rehashed_lock_cannot_replace_sealed_calibration(self):
        d = fixture("scorer_calibration")
        features = [dict(winner="MERO", whole=-9, margin=1, local=0, key=0,
                         key_frames=0, open_id=None) for _ in d["rows"]]
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "lock.json"
            ev.write(lock, {"thresholds": s.grid()[0]})
            with patch.object(ev, "read_native", return_value=(d, {}, {}, features)):
                with self.assertRaisesRegex(ValueError, "calibration failed"):
                    release.calibration_lock(Path(td), "a"*64, lock, s.object_hash(ev.read(lock)))

    def test_g2_needs_passing_g1_and_same_call_native_abi(self):
        src = ev.read(release.SOURCES)
        s1 = src["preregistered"]["scorer_blind"]
        d = fixture("scorer_blind")
        d["batch_id"] = s1["batch_id"]
        e = {"role": d["role"], "batch_id": d["batch_id"], "protocol_sha256": src["protocol_sha256"],
             "scorer_sha256": src["scorer_sha256"], "thresholds_sha256": "9"*64,
             "rows": [{"condition_id": r["condition_id"], "acoustic_id": r["condition_id"]} for r in d["rows"]]}
        g = ev.gates(d, e, s1["design_sha256"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gate.json"
            ev.write(path, g)
            self.assertIsNone(release.verify_blind_pass(path, s.object_hash(g), src, "9"*64))
            g["counts"]["own_supported"]["MERO"] = 9
            path.unlink()
            ev.write(path, g)
            with self.assertRaisesRegex(ValueError, "coverage failed"):
                release.verify_blind_pass(path, s.object_hash(g), src, "9"*64)
            # Even a self-consistent wrapper digest and same-length intent tokens
            # do not establish that the native invocation consumed those IDs.
            raw = Path(td) / "journal.json"
            body = {"inspect_input_target_ids": [71, 42], "native_target_tokens": 2,
                    "reference": "a"*64, "seed": 42, "pcm_sha256": "b"*64}
            ev.write(raw, dict(body, journal_sha256=s.object_hash(body)))
            with self.assertRaisesRegex(ValueError, "unsupported VoxCPM native journal"):
                release.require_voxcpm_native_journal(raw)
            with self.assertRaisesRegex(ValueError, "registered same-call"):
                release.require_voxcpm_native_journal(None)


class CompositeBundleTests(unittest.TestCase):
    def test_pins_match_public_source_and_model(self):
        import final_ipa_private_bundle as bundle
        folder = Path(__file__).resolve().parents[1] / 'research/final-ipa-sources/iteration6'
        candidate = json.loads((folder / 'candidate.json').read_bytes())
        self.assertEqual(candidate['complete_executable_archive']['raw_sha256'], bundle.ARCHIVE_SHA)
        self.assertEqual(candidate['complete_executable_archive']['bytes'], bundle.ARCHIVE_SIZE)
        for file, pin in [('MODEL.json', bundle.MODEL_SHA), ('protocol.json', bundle.PROTOCOL_SHA),
                          ('registration.json', bundle.REGISTRATION_SHA)]:
            self.assertEqual(bundle.digest((folder / file).read_bytes()), pin)

    def test_missing_or_incomplete_private_bundle_is_rejected(self):
        import final_ipa_private_bundle as bundle
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'original private'):
                bundle.unpack(root / 'missing.zip', root)
            (root / bundle.INDEX).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'unexpected private package inventory'):
                bundle.unpack(root, root)

    def test_optimized_interpreter_rejects_before_private_readback(self):
        import subprocess
        import sys
        entry = Path(__file__).resolve().with_name('english_voxcpm_v7_evaluate.py')
        result = subprocess.run([sys.executable, '-O', str(entry), 'composite-ipa', '--bundle',
                                 'missing.zip', '--verify-bundle'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('assertion checks enabled', result.stderr)


if __name__ == "__main__":
    unittest.main()
