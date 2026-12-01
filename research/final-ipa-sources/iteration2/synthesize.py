"""Load frozen native generators and render each committed private design once."""
import ctypes as C
import hashlib
import math
from pathlib import Path
import secrets
import tempfile
import wave

import numpy as np
from scipy.signal import resample_poly

from batch import (HERE, INVENTORY, ROLES, ROWS, cells_for, pins, read, require,
                   save, sha, source_files, validate_sources, verify_blind_lock)
import render as first


def parameter_voices(sources, engine, directory):
    for name, digest in engine["runtime_sha256"].items():
        first.checked(first.FLITE_LIB / name, digest)
    api = C.CDLL(str(first.FLITE_LIB / "libflite.so.2.2"))
    us = C.CDLL(str(first.FLITE_LIB / "libflite_usenglish.so.2.2"))
    cmu = C.CDLL(str(first.FLITE_LIB / "libflite_cmulex.so.2.2"))
    api.flite_init()
    api.flite_add_lang.argtypes = [C.c_char_p, C.c_void_p, C.c_void_p]
    # Flite retains the address of this name for its language registry.
    api.flite_add_lang(b"eng", us.usenglish_init, cmu.cmulex_init)
    api.flite_voice_load.argtypes = [C.c_char_p]
    api.flite_voice_load.restype = C.c_void_p
    api.flite_phones_to_speech.argtypes = [C.c_char_p, C.c_void_p, C.c_char_p]
    api.flite_phones_to_speech.restype = C.c_float
    voices = {}
    for source in sources:
        file = directory / source["asset_path"]
        data = file.read_bytes()
        require(len(data) == source["bytes"] and data.startswith(b"CMU_FLITE_CG_VOXDATA-v2.0\0")
                and hashlib.sha256(data).hexdigest() == source["asset_sha256"]
                and hashlib.sha512(data).hexdigest() == source["sha512"]
                and hashlib.blake2b(data).hexdigest() == source["blake2b"], "CMU voice database identity")
        voice = api.flite_voice_load(bytes(file))
        require(voice, "unloadable CMU CG parameter voice")
        voices[source["voice"]] = voice

    def synth(source, cell, seed):
        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "native.wav"
            duration = api.flite_phones_to_speech(cell[2].encode(), voices[source["voice"]], bytes(wav))
            require(duration > 0, "incomplete Flite native return")
            with wave.open(str(wav)) as stream:
                require(stream.getnchannels() == 1 and stream.getsampwidth() == 2, "Flite PCM contract")
                samples = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
                return samples.astype(np.float32) / 32768, stream.getframerate()
    return synth


def render(args):
    reg = read(args.registration)
    first.checked(args.registration, args.registration_sha256)
    commitment = reg["preregistered"][args.role]
    directory = args.private / args.role
    design = directory / "design.json"
    first.checked(design, commitment["design_sha256"])
    first.checked(args.history, reg["historical_pcm_sha256"])
    excluded = set(read(args.history))
    require(len(excluded) == reg["historical_pcm_count"] and pins(*excluded), "historical PCM exclusions")
    if args.role == ROLES[1]:
        excluded.update(verify_blind_lock(reg, args.calibration_dir, args.lock_sha256))
        calibration = read(args.calibration_dir / "CALIBRATION.json")
        require(calibration["source_registration_sha256"] == args.registration_sha256, "calibration registration")
    d = read(design)
    require(d["source_files"] == reg["source_files"] == source_files() and d["role"] == args.role
            and all(d[k] == reg[k] for k in ("worker_sha256", "protocol_sha256", "scorer_sha256", "historical_pcm_sha256"))
            and d["batch_id"] == commitment["batch_id"] and len(d["rows"]) == ROWS[args.role], "source binding")
    inventory = read(INVENTORY)
    validate_sources(inventory)
    settings = read(HERE.parent / "inventory.json")["engines"]
    sources = {r["voice_family"]:r for r in inventory["sources"] if r["role"] == args.role}
    renderers = {}
    for engine in sorted({r["engine"] for r in sources.values()}):
        group = [r for r in sources.values() if r["engine"] == engine]
        if engine == "espeak-ng-formant":
            renderers[engine] = first.espeak_formant(group, settings[engine])
        elif engine == "flite-clustergen":
            renderers[engine] = parameter_voices(group, settings[engine], args.assets)
        else:
            renderers[engine] = first.piper_neural(group, settings[engine], args.assets)
    cells = cells_for(args.role)
    output = directory / "controls"
    output.mkdir(mode=0o700, exist_ok=False)
    blind = output / "blind"
    blind.mkdir(mode=0o700)
    records = []
    libc = C.CDLL(None)
    libc.srand.argtypes = [C.c_uint]
    for row in d["rows"]:
        ident = row["id"]
        cell = row["partial_family"] + "_partial" if row["condition_id"] == "PARTIAL" else row["condition_id"]
        save(output / (ident + ".started.json"), {"attempt":1, "design_sha256":commitment["design_sha256"]})
        libc.srand(row["seed"])
        samples, hz = renderers[row["engine"]](sources[row["voice_family"]], cells[cell], row["seed"])
        ratio = math.gcd(hz,16000)
        converted = resample_poly(samples, 16000 // ratio, hz // ratio)
        require(640 <= len(converted) <= 160000 and np.isfinite(converted).all() and np.any(converted),
                "invalid complete waveform")
        pcm = np.rint(np.clip(converted, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
        digest = hashlib.sha256(pcm).hexdigest()
        require(digest not in excluded, "overlapping cohort or historical PCM")
        excluded.add(digest)
        wav = blind / (ident + ".wav")
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
        record = {"id":ident, "samples":len(pcm) // 2, "pcm_sha256":digest, "wav_sha256":sha(wav)}
        save(output / (ident + ".returned.json"), record)
        records.append(record)
    secrets.SystemRandom().shuffle(records)
    save(blind / "manifest.json", {"schema":1, "sample_rate":16000, "rows":records})
    print(f"{len(records)} complete unique waveforms; manifest sha256 {sha(blind / 'manifest.json')}")
