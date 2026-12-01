"""No-model regression tests for actual-call boundaries and immutable runtime locks."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
import english_voxcpm_v7_observe as observe
import english_voxcpm_v7_generate as generate


class ObserverRuntimeTests(unittest.TestCase):
    def test_wrong_python_stops_before_package_lookup_or_model_setup(self):
        with mock.patch.object(observe.platform, "python_version", return_value="3.12.14"), \
             mock.patch.object(observe.importlib.metadata, "distributions") as distributions:
            with self.assertRaisesRegex(ValueError, "EXACT_MODEL_PYTHON"):
                observe._runtime_snapshot("qwen")
            distributions.assert_not_called()

    def test_complete_distribution_set_must_equal_constraints(self):
        expected = {"pip": "25.3", "torch": "2.9.1+cpu"}
        distributions = [SimpleNamespace(metadata={"Name": k}, version=v) for k, v in expected.items()]
        with mock.patch.object(observe.platform, "python_version", return_value=observe.PYTHON_VERSION), \
             mock.patch.object(observe, "_requirements", return_value=(expected, "c" * 64)), \
             mock.patch.object(observe.importlib.metadata, "distributions", return_value=distributions):
            snapshot = observe._runtime_snapshot("qwen")
            self.assertEqual(snapshot["resolved_distributions"], expected)
            self.assertEqual(snapshot["resolved_distributions_sha256"], observe.sha(observe.canonical(expected)))
            distributions.append(SimpleNamespace(metadata={"Name": "Unpinned_Package"}, version="1.0"))
            with self.assertRaisesRegex(ValueError, "ALL_INSTALLED_DISTRIBUTIONS"):
                observe._runtime_snapshot("qwen")

    def test_post_load_asset_byte_hash_is_independently_recomputed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weight"
            path.write_bytes(b"original-fixed-checkpoint")
            expected = observe._file_pin(path)
            self.assertEqual(observe._file_pin(path, expected), expected)
            path.write_bytes(b"changed--fixed-checkpoint")
            with self.assertRaisesRegex(ValueError, "POST_INITIALIZATION_ASSET_BYTES"):
                observe._file_pin(path, expected)

    def _lock(self, provider="qwen"):
        expected, constraints_sha = observe._requirements(provider)
        files = {name: {"bytes": pin.get("bytes", 100000001), "sha256": pin["sha256"]}
                 for name, pin in observe._asset_expectations(provider).items()}
        return {"observer": observe.identity(provider), "python_version": observe.PYTHON_VERSION,
                "python_implementation": "CPython", "runtime_versions": observe.TEXT_RUNTIME[provider],
                "resolved_distributions": expected,
                "resolved_distributions_sha256": observe.sha(observe.canonical(expected)),
                "requirements_sha256": constraints_sha,
                "verified_asset_files": files, "verified_asset_files_sha256": observe.sha(observe.canonical(files)),
                "call_accounting": observe.CALL_ACCOUNTING, "network_policy": observe.NETWORK_POLICY,
                "initialization_model_calls": 0, "target_conditioned": False}

    def test_readback_rejects_runtime_or_weight_identity_drift(self):
        lock = self._lock()
        self.assertTrue(observe._verify_runtime_lock("qwen", lock))
        changed = deepcopy(lock)
        changed["resolved_distributions"]["pip"] = "0.0"
        changed["resolved_distributions_sha256"] = observe.sha(observe.canonical(changed["resolved_distributions"]))
        with self.assertRaisesRegex(ValueError, "EXACT_CAPTURED_RUNTIME_LOCK"):
            observe._verify_runtime_lock("qwen", changed)
        changed = deepcopy(lock)
        changed["verified_asset_files"]["model/model.safetensors"]["sha256"] = "0" * 64
        changed["verified_asset_files_sha256"] = observe.sha(observe.canonical(changed["verified_asset_files"]))
        with self.assertRaisesRegex(ValueError, "VERIFIED_MODEL_ASSET_IDENTITY"):
            observe._verify_runtime_lock("qwen", changed)

    def _fixture(self, root):
        source, output = root / "source", root / "observer"
        source.mkdir(); output.mkdir()
        rows = []
        for i in range(12):
            name = "blind-%02d" % i
            pcm = (i + 1).to_bytes(2, "little") * 1600
            pcm_path, wav_path = source / (name + ".pcm"), source / (name + ".wav")
            pcm_path.write_bytes(pcm)
            with wave.open(str(wav_path), "wb") as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000); wav.writeframes(pcm)
            rows.append({"id": name, "pcm_path": pcm_path.name, "wav_path": wav_path.name,
                         "pcm_samples": 1600, "pcm_sha256": observe.sha(pcm),
                         "wav_sha256": observe.sha(wav_path.read_bytes())})
        observe.write(source / "BLIND_SOURCE.json", {"rows": rows})
        identity = {"repository": "jiying2007/kws-data", "run_id": "46224271719",
                    "commit": "665db462623ef877dd62e98ae2f96734d4fb6c08", "run_attempt": "1", "event": "push"}
        source_sha = observe.sha((source / "BLIND_SOURCE.json").read_bytes())
        observe.write(output / "STARTED.json", {"schema": observe.SCHEMA, "provider": "qwen", "run": identity,
                      "source_sha256": source_sha, "denominator": 12, "maximum_calls": 12, **observe.FLAGS})
        observe.write(output / "MODEL_LOAD_STARTED.json", {"provider": "qwen", "actual_forward_attempts": 0})
        observe.write(output / "MODEL_LOCK.json", self._lock())
        return source, output, rows, identity, source_sha

    def _readback(self, source, output, rows, identity):
        with mock.patch.object(observe, "source_check"), \
             mock.patch.object(generate, "validate_blind_source", return_value=({"rows": rows}, rows)):
            return observe.readback(provider="qwen", source_root=source, observer_root=output,
                                    plan={}, run_identity=identity)

    def test_native_failure_and_capture_failure_preserve_distinct_counts(self):
        for fail_stage, expected_returns in (("forward", 11), ("capture", 12)):
            with self.subTest(stage=fail_stage), tempfile.TemporaryDirectory() as temp:
                source, output, rows, identity, source_sha = self._fixture(Path(temp))
                calls = []
                def prepare(pcm, wav, row):
                    return wav.stem
                def forward(name):
                    calls.append(name)
                    if name == "blind-00" and fail_stage == "forward":
                        raise RuntimeError("private failure fixture")
                    return name
                def materialize(name):
                    if name == "blind-00" and fail_stage == "capture":
                        raise ValueError("private materialization fixture")
                    return "fixture output"
                ledger = observe.initial_rows(rows)
                observe._execute_rows("qwen", source, rows, output, identity, source_sha,
                                      (prepare, forward, materialize), ledger)
                observe._finish(output, "qwen", ledger, identity, source_sha, None)
                readback = self._readback(source, output, rows, identity)
                self.assertEqual(len(calls), 12)
                self.assertEqual(len(set(calls)), 12)
                self.assertEqual(readback["summary"]["actual_forward_attempts"], 12)
                self.assertEqual(readback["summary"]["native_forward_returns"], expected_returns)
                self.assertEqual(readback["summary"]["completed_count"], 11)
                self.assertTrue(readback["summary"]["model_identity_verified"])
                self.assertEqual(readback["rows"][1]["capture_sha256"], ledger[1]["capture_sha256"])
                self.assertEqual(set(readback["rows"][1]["stage_sha256"]),
                                 {"STARTED", "FORWARD_STARTED", "FORWARD_RETURNED", "CAPTURE"})
                with self.assertRaisesRegex(ValueError, "FRESH_BOUNDED_INPUT_LEDGER"):
                    observe._execute_rows("qwen", source, rows, output, identity, source_sha,
                                          (prepare, forward, materialize), ledger)
                self.assertEqual(len(calls), 12)

    def test_initialization_does_not_count_as_inference_and_timeout_is_not_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, rows, identity, source_sha = self._fixture(Path(temp))
            ledger = observe.initial_rows(rows)
            calls = []
            def forward(prepared):
                calls.append(prepared)
                raise TimeoutError("bounded fixture timeout")
            with self.assertRaises(TimeoutError):
                observe._execute_rows("qwen", source, rows, output, identity, source_sha,
                                      (lambda pcm, wav, row: wav.name, forward, str), ledger)
            observe._finish(output, "qwen", ledger, identity, source_sha, "TimeoutError")
            result = self._readback(source, output, rows, identity)
            self.assertEqual(len(calls), 1)
            self.assertEqual(result["summary"]["actual_forward_attempts"], 1)
            self.assertEqual(result["summary"]["native_forward_returns"], 0)
            self.assertEqual(result["summary"]["completed_count"], 0)
            self.assertEqual(result["summary"]["not_started_count"], 11)

    def test_model_lock_without_any_row_is_zero_inference_not_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output, rows, identity, source_sha = self._fixture(Path(temp))
            observe._finish(output, "qwen", observe.initial_rows(rows), identity, source_sha,
                            "Stopped before first inference")
            result = self._readback(source, output, rows, identity)
            self.assertEqual(result["summary"]["actual_forward_attempts"], 0)
            self.assertEqual(result["summary"]["completed_count"], 0)
            self.assertEqual(result["summary"]["status"], "INCOMPLETE")

    def test_independent_recount_rejects_forged_summary_and_stage(self):
        for forged_stage in (False, True):
            with self.subTest(stage=forged_stage), tempfile.TemporaryDirectory() as temp:
                source, output, rows, identity, source_sha = self._fixture(Path(temp))
                ledger = observe.initial_rows(rows)
                observe._execute_rows("qwen", source, rows, output, identity, source_sha,
                                      (lambda pcm, wav, row: None, lambda batch: "fixture", str), ledger)
                observe._finish(output, "qwen", ledger, identity, source_sha, None)
                if forged_stage:
                    path = output / "rows" / rows[0]["id"] / "FORWARD_RETURNED.json"
                    modified = observe.read(path)
                    modified["forward_returned"] = False
                    reason = "DURABLE_NATIVE_STAGE_COUNTERS"
                else:
                    path = output / "RESULT.json"
                    modified = observe.read(path)
                    modified["actual_forward_attempts"] = 0
                    reason = "ACTUAL_CALL_COUNTERS_RECOMPUTED"
                path.write_bytes(observe.canonical(modified))
                # Re-sign the outer inventory so this specifically exercises independent recount.
                (output / "FILES.json").write_bytes(observe.canonical({"schema": observe.SCHEMA + "/files",
                    "self_excluded": "FILES.json", "files": observe.file_records(output)}))
                with self.assertRaisesRegex(ValueError, reason):
                    self._readback(source, output, rows, identity)

    def test_environment_failure_remains_unknown_not_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            source, populated, rows, identity, source_sha = self._fixture(Path(temp))
            output = Path(temp) / "unobserved"
            output.mkdir()
            receipt = {"stage": "qwen", "run": identity, "command_step_outcome": "failure",
                "has_terminal_result": False, "diagnostic_only": True, "training_allowed": False,
                "retry_count": 0, "missing_terminal_is_zero": False, "actual_model_calls": None,
                "environment_stage": "dependency_install", "environment_status": "TIMEOUT",
                "failure_code": "DEPENDENCY_INSTALL_TIMEOUT",
                "resources": {"cpu_count": 4, "disk_free_bytes": 20000000000,
                              "memory_total_bytes": 8000000000, "memory_available_bytes": 7000000000}}
            observe.write(output / "UNOBSERVED.json", receipt)
            result = self._readback(source, output, rows, identity)
            self.assertIsNone(result["summary"]["actual_forward_attempts"])
            self.assertEqual(result["summary"]["unknown_count"], 12)
            receipt["resources"]["private_error"] = "forbidden"
            (output / "UNOBSERVED.json").write_bytes(observe.canonical(receipt))
            with self.assertRaisesRegex(ValueError, "FIXED_ENVIRONMENT_RESOURCE_METRICS"):
                self._readback(source, output, rows, identity)

    def test_parakeet_uses_one_child_call_without_implicit_warmup(self):
        import english_parakeet_real_once as pinned
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(pinned, "verify_runtime", return_value=(Path("/fixed/nemo-speech"), {})), \
             mock.patch.object(pinned, "verify_gguf", return_value=(Path("/fixed/model.gguf"), {})), \
             mock.patch.object(observe, "_file_pin", return_value={"bytes": 1, "sha256": "a" * 64}), \
             mock.patch.object(observe.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "fixture", "")) as run:
            backend, lock = observe._load_text("parakeet", Path(temp))
            run.assert_not_called()
            native = backend[1](Path(temp) / "original.wav")
            self.assertEqual(backend[2](native), "fixture")
            run.assert_called_once()
            self.assertIn("--no-warmup", run.call_args.args[0])
            self.assertNotIn("--stream", run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["timeout"], 180)
            self.assertEqual(lock["initialization_status"], "ASSETS_VERIFIED_NATIVE_LOAD_OCCURS_INSIDE_INVOCATION")

    def test_whisper_uses_single_native_decode_and_no_transcribe_loop(self):
        import english_whisper_real_once as pinned
        class Array:
            shape = (1600,)
            def astype(self, dtype): return self
            def __truediv__(self, value): return self
        original = Array()
        padded = SimpleNamespace(shape=(480000,))
        mel = SimpleNamespace(shape=(80, 3000))
        steps = []
        def pad_waveform(array, length):
            self.assertIs(array, original)
            self.assertEqual(length, 480000)
            steps.append("waveform_padding")
            return padded
        def compute_mel(array, *, n_mels):
            self.assertIs(array, padded)
            self.assertEqual(n_mels, 80)
            self.assertEqual(steps, ["waveform_padding"])
            steps.append("log_mel")
            return mel
        np = SimpleNamespace(frombuffer=mock.Mock(return_value=original), float32="float32")
        torch = SimpleNamespace(set_num_threads=lambda n: None)
        engine = SimpleNamespace(dims=SimpleNamespace(n_mels=80),
                                 decode=mock.Mock(return_value=SimpleNamespace(text="fixture")),
                                 transcribe=mock.Mock(side_effect=AssertionError("must not run")))
        whisper = SimpleNamespace(__file__="/fixed/whisper/__init__.py", load_model=lambda *a, **kw: engine,
                    DecodingOptions=lambda **kw: kw, audio=SimpleNamespace(N_SAMPLES=480000, N_FRAMES=3000),
                    log_mel_spectrogram=mock.Mock(side_effect=compute_mel),
                    pad_or_trim=mock.Mock(side_effect=pad_waveform))
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.dict(sys.modules, {"numpy": np, "torch": torch, "whisper": whisper}), \
             mock.patch.object(pinned, "pinned_model", return_value=Path("/fixed/small.pt")), \
             mock.patch.object(observe, "_file_pin", side_effect=lambda path, expected, **kw: expected):
            backend, _ = observe._load_text("whisper", Path(temp))
            engine.decode.assert_not_called()
            pcm = b"\x34\x12" * 1600
            prepared = backend[0](pcm, Path("/original.wav"), {"pcm_samples": 1600})
            self.assertIs(prepared, mel)
            self.assertEqual(steps, ["waveform_padding", "log_mel"])
            np.frombuffer.assert_called_once_with(pcm, dtype="<i2")
            whisper.pad_or_trim.assert_called_once()
            whisper.log_mel_spectrogram.assert_called_once()
            engine.decode.assert_not_called()
            self.assertEqual(backend[2](backend[1](prepared)), "fixture")
            engine.decode.assert_called_once()
            self.assertIs(engine.decode.call_args.args[0], mel)
            engine.transcribe.assert_not_called()
            options = engine.decode.call_args.args[1]
            self.assertTrue(options["without_timestamps"])
            self.assertEqual(options["temperature"], 0.0)
            self.assertEqual(options["language"], "en")
            self.assertIsNone(options["beam_size"])
            # These inputs must fail before any conversion, padding or native call;
            # pad_or_trim must never crop an overlong or misdeclared original PCM.
            for invalid_pcm, samples in ((b"\0\0" * 480001, 480001), (b"\0\0", 2), (b"", 0)):
                with self.assertRaisesRegex(ValueError, "WHISPER_COMPLETE_PCM_WITHOUT_TRIMMING"):
                    backend[0](invalid_pcm, Path("/original.wav"), {"pcm_samples": samples})
            self.assertEqual(np.frombuffer.call_count, 1)
            self.assertEqual(whisper.pad_or_trim.call_count, 1)
            self.assertEqual(whisper.log_mel_spectrogram.call_count, 1)
            self.assertEqual(engine.decode.call_count, 1)


if __name__ == "__main__":
    unittest.main()
