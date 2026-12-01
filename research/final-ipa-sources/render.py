"""Render an enrolled cohort once, keeping source labels outside the observer mount."""
import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import secrets
import subprocess
import tempfile
import wave

import numpy as np
from scipy.signal import resample_poly

from enroll import CELLS, HERE, INVENTORY, save, sha

FLITE_LIB = Path("/usr/lib/x86_64-linux-gnu")


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"asset identity changed: {path.name}")


def espeak_formant(sources, engine):
    import espeakng_loader

    if importlib.metadata.version("espeakng-loader") != "0.2.4":
        raise ValueError("wrong eSpeak runtime")
    assets = Path(espeakng_loader.__file__).parent
    for source in sources:
        checked(assets / source["asset_path"], source["asset_sha256"])
    checked(Path(espeakng_loader.get_library_path()), engine["library_sha256"])
    checked(Path(espeakng_loader.get_data_path()) / "lang/gmw/en-US", engine["language_sha256"])
    # Reuse the audited callback, synchronous collection and frozen 165 wpm.
    path = HERE.parent / "synthetic-controls-v7/render.py"
    checked(path, engine["callback_source_sha256"])
    spec = importlib.util.spec_from_file_location("synthetic_control_render", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    synth = module.formant()
    return lambda src, cell, seed: synth("en-us+" + src["voice"], {"espeak": cell[1]})


def flite_cg(sources, engine):
    for name, digest in engine["runtime_sha256"].items():
        checked(FLITE_LIB / name, digest)
    api = ctypes.CDLL(str(FLITE_LIB / "libflite.so.2.2"))
    api.flite_init()
    api.flite_phones_to_speech.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.c_char_p)
    api.flite_phones_to_speech.restype = ctypes.c_float
    voices = {}
    for source in sources:
        path = FLITE_LIB / source["asset_path"]
        checked(path, source["asset_sha256"])
        symbols = subprocess.check_output(["nm", "-D", path], text=True)
        speaker = source["voice"]
        if " U cg_synth" not in symbols or f"cmu_us_{speaker}_cg_db" not in symbols or any(
                name in symbols for name in ("diphone", "clunits", "lpcres", "sts_list", "residual", "load_riff")):
            raise ValueError("expected parametric ClusterGen voice")
        model = ctypes.CDLL(str(path))
        register = getattr(model, "register_cmu_us_" + speaker)
        register.argtypes, register.restype = [ctypes.c_char_p], ctypes.c_void_p
        voice = register(None)
        if not voice:
            raise ValueError("cannot register ClusterGen model")
        voices[speaker] = model, voice

    def synth(src, cell, seed):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "synth.wav"
            duration = api.flite_phones_to_speech(cell[2].encode(), voices[src["voice"]][1], bytes(wav))
            if duration <= 0:
                raise ValueError("ClusterGen empty synthesis")
            with wave.open(str(wav)) as stream:
                if stream.getnchannels() != 1 or stream.getsampwidth() != 2:
                    raise ValueError("unexpected ClusterGen format")
                return np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype(np.float32) / 32768, stream.getframerate()
    return synth


def piper_neural(sources, engine, directory):
    import onnxruntime
    from piper import PiperVoice, SynthesisConfig

    if importlib.metadata.version("piper-tts") != "1.8.0" or directory is None:
        raise ValueError("Piper 1.8.0 and the pinned local asset directory are required")
    weights = directory / Path(sources[0]["asset_path"]).name
    config = directory / Path(engine["config_path"]).name
    checked(weights, sources[0]["asset_sha256"])
    checked(config, engine["config_sha256"])
    ids = json.loads(config.read_bytes())["speaker_id_map"]
    model = PiperVoice.load(weights, config_path=config, use_cuda=False)
    for source in sources:
        if ids["p" + source["source_parent"].split(":")[1]] != source["voice"]:
            raise ValueError("Piper speaker ancestry mismatch")

    def synth(src, cell, seed):
        phrase = "[[" + cell[3] + "]]"
        phonemes = [p for group in model.phonemize(phrase) for p in group]
        if phonemes != list(cell[3]) or any(p not in model.config.phoneme_id_map for p in phonemes if p != " "):
            raise ValueError("Piper explicit phoneme preflight")
        onnxruntime.set_seed(seed)
        # Noise scales zero remove ONNX internal sampling variation.
        params = SynthesisConfig(speaker_id=src["voice"], noise_scale=0.0, noise_w_scale=0.0,
                                 length_scale=1.0, normalize_audio=False)
        chunks = list(model.synthesize(phrase, params))
        if len(chunks) != 1 or chunks[0].sample_rate != 22050 or chunks[0].sample_channels != 1:
            raise ValueError("Piper incomplete native return")
        return np.frombuffer(chunks[0].audio_int16_bytes, "<i2").astype(np.float32) / 32768, 22050
    return synth


def render(design, commitment, output, piper_assets):
    checked(design, commitment)
    d = json.loads(design.read_bytes())
    checked(HERE / "render.py", d["renderer_sha256"])
    checked(INVENTORY, d["inventory_sha256"])
    checked(CELLS, d["cells_sha256"])
    inventory = json.loads(INVENTORY.read_bytes())
    cells = json.loads(CELLS.read_bytes())
    sources = {s["voice_family"]: s for s in inventory["sources"] if s["role"] == d["role"]}
    grouped = {name: [s for s in sources.values() if s["engine"] == name]
               for name in {s["engine"] for s in sources.values()}}
    renderers = {}
    for name, group in grouped.items():
        settings = inventory["engines"][name]
        if name == "espeak-ng-formant":
            renderers[name] = espeak_formant(group, settings)
        elif name == "flite-clustergen":
            renderers[name] = flite_cg(group, settings)
        else:
            renderers[name] = piper_neural(group, settings, piper_assets)
    # A pre-existing directory, even with a partial record, cannot be retried.
    output.mkdir(mode=0o700)
    blind = output / "blind"
    blind.mkdir(mode=0o700)
    records = []
    libc = ctypes.CDLL(None)
    libc.srand.argtypes = [ctypes.c_uint]
    for row in d["rows"]:
        src = sources[row["voice_family"]]
        condition = row["condition_id"]
        cell = row["partial_family"] + "_partial" if condition == "PARTIAL" else condition
        spec = {**cells["named"], **cells["common"], **cells[d["role"]]}[cell]
        ident = row["id"]
        save(output / (ident + ".started.json"), {"attempt": 1, "design_sha256": commitment})
        libc.srand(row["seed"])
        samples, hz = renderers[row["engine"]](src, spec, row["seed"])
        common = math.gcd(hz, 16000)
        converted = resample_poly(samples, 16000 // common, hz // common)
        if not 640 <= len(converted) <= 160000 or not np.isfinite(converted).all() or np.max(np.abs(converted)) == 0:
            raise ValueError("empty or invalid complete waveform")
        pcm = np.rint(np.clip(converted, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
        wav = blind / (ident + ".wav")
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
        record = {"id": ident, "samples": len(pcm) // 2, "pcm_sha256": hashlib.sha256(pcm).hexdigest(), "wav_sha256": sha(wav)}
        save(output / (ident + ".returned.json"), record)
        records.append(record)
    if len({r["pcm_sha256"] for r in records}) != len(d["rows"]):
        raise ValueError("duplicate PCM in full cohort")
    secrets.SystemRandom().shuffle(records)
    save(blind / "manifest.json", {"schema": 1, "sample_rate": 16000, "rows": records})
    print(json.dumps({"count": len(records), "design_sha256": commitment, "manifest_sha256": sha(blind / "manifest.json")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("design", type=Path)
    cli.add_argument("commitment")
    cli.add_argument("output", type=Path)
    cli.add_argument("--piper-assets", type=Path)
    args = cli.parse_args()
    render(args.design, args.commitment, args.output, args.piper_assets)
