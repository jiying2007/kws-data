"""Register both prospective G1 roles, then render at most one attempt per row."""

import argparse
from collections import Counter
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import secrets
import sys
import wave

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(HERE), str(BASE / "iteration3"), str(BASE / "iteration2"), str(BASE)]
import render as native
from verify import AUTOMATION
from enroll import save, sha
from batch import ROLES, ROWS, SHAPE, read, require, pins, verify_blind_lock
import flite_events
from espeak_events import formant
from flite_native import create as create_flite

CAL, BLIND = ROLES
SEED = {CAL: 7201000, BLIND: 8201000}
SOURCE_FILES = [
    "iteration4/study.py",
    "iteration4/inventory.json",
    "iteration4/open.json",
    "iteration4/flite_native.py",
    "iteration3/espeak_events.py",
    "iteration3/flite_events.py",
    "iteration2/open-conditions.json",
    "iteration2/batch.py",
    "enroll.py",
    "render.py",
    "cells.json",
]


def bindings():
    files = {p: sha(BASE / p) for p in SOURCE_FILES}
    files["inventory.json"] = files["iteration4/inventory.json"]
    return files


def cells(role):
    original = read(BASE / "cells.json")
    return {
        **original["named"],
        **original["common"],
        **read(BASE / "iteration2/open-conditions.json")["common"],
        **read(HERE / "open.json")[role],
    }


def verify_source_identities(rows, prior_rows):
    historical = {row["asset_sha256"] for row in prior_rows if row["engine"] != "piper-libritts-high"}
    new = [row["asset_sha256"] for row in rows if row["engine"] != "piper-libritts-high"]
    require(len(new) == len(set(new)) == 12 and historical.isdisjoint(new), "native asset reuse")
    require(
        not {"espeak-ng-definition:f3", "espeak-ng-definition:m3"}.intersection(
            row["source_parent"] for row in rows
        ),
        "earlier eSpeak control source",
    )
    spec = importlib.util.spec_from_file_location(
        "legacy_voice_recipe", AUTOMATION / "english_synthetic192_recipe.py"
    )
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    people = set(map(str, [*legacy.OLD_LIBRI_IDS, *legacy.OLD_PIPER_IDS]))
    indices = set(range(58)) | set(range(400, 508)) | {index for index, _ in legacy.NEW_VOICES}
    panel = AUTOMATION / "english_v6_b27_panels"
    ancestry, assessment = read(panel / "ancestry.json"), read(panel / "assessment.json")
    people.update(ancestry["synthetic_excluded_people"])
    people.update(ancestry["canonical_people"])
    for side in ("primary", "replication"):
        people.update(assessment[side]["natural"]["speakers"])
        people.update(v[1:] for v in assessment[side]["synthetic"]["speaker_id_map"].values())
    cfg = read(AUTOMATION / "english_v6_b22_panels/piper-config.json")["speaker_id_map"]
    for row in rows:
        name = row["voice"]
        if row["engine"] == "piper-libritts-high":
            sid = row["source_parent"].removeprefix("libri-speaker:")
            require(
                sid not in people and name not in indices and cfg.get("p" + sid) == name,
                "Piper person or index exposure",
            )
        elif row["engine"] == "flite-clustergen":
            require(
                row["source_parent"] == "cmu-arctic:" + name
                and row["asset_path"] == f"cmu_us_{name}.flitevox",
                "Flite identity",
            )
        else:
            require(
                row["source_parent"] == "espeak-ng-definition:" + name
                and row["asset_path"] == f"espeak-ng-data/voices/!v/{name}",
                "eSpeak identity",
            )


def inventory():
    data = read(HERE / "inventory.json")
    prior_rows = []
    for name, digest in data["histories"].items():
        require(sha(BASE / name) == digest, "historical inventory digest")
        prior_rows.extend(read(BASE / name)["sources"])
    prior = {r["source_parent"] for r in prior_rows}
    rows = data["sources"]
    verify_source_identities(rows, prior_rows)
    require(
        len(prior) == 54
        and len(rows) == len({r["source_parent"] for r in rows}) == 18
        and not prior.intersection(r["source_parent"] for r in rows)
        and all(
            r["voice_family"] == r["source_parent"] and r["clone_reference_parents"] == [] for r in rows
        ),
        "disjoint ancestry",
    )
    for role, shape in SHAPE.items():
        require(Counter(r["engine"] for r in rows if r["role"] == role) == shape, "engine allocation")
    historic_open = [
        read(BASE / "cells.json"),
        read(BASE / "iteration2/open-conditions.json"),
        read(BASE / "iteration3/open.json"),
        read(HERE / "open.json"),
    ]
    open_strings = [cell[0] for obj in historic_open for role in ROLES for cell in obj[role].values()]
    require(len(set(open_strings)) == len(open_strings) == 16, "fresh open prompts")
    return data


def history(path):
    d = read(path)
    require(
        d == sorted(set(d)) and len(d) >= 6130 and pins(*d), "complete prior and development PCM history"
    )
    return set(d)


def register(a):
    inv = inventory()
    used = history(a.history)
    canonical = read(BASE.parent / "aligned-ipa-v2/protocol.json")
    registry = read(a.registry)
    require(
        pins(a.worker, a.scorer)
        and registry.get("historical_pcm_sha256") == sha(a.history)
        and registry.get("historical_pcm_count") == len(used),
        "scorer registry or PCM history mismatch",
    )
    require(
        not a.registration.exists() and not any((a.private / k).exists() for k in ROLES),
        "existing enrollment",
    )
    previous_ids = set()
    commitments = {}
    frozen = dict(
        scorer_sha256=a.scorer,
        protocol_sha256=sha(a.registry),
        worker_sha256=a.worker,
        historical_pcm_sha256=sha(a.history),
        source_files=bindings(),
    )
    for role in ROLES:
        table = cells(role)
        open_phones = {k: [table[k][0]] for k in ("HEY", "OPEN_HEY", "OPEN_PLAIN")}
        open_phones["PARTIAL"] = [table[k + "_partial"][0] for k in ("MERO", "VOSEN")]
        rows = []
        for pos, voice in enumerate(r for r in inv["sources"] if r["role"] == role):
            for i, cell in enumerate([*canonical["phones"], *canonical["open"]]):
                ident = secrets.token_hex(16)
                require(ident not in previous_ids, "opaque identity collision")
                previous_ids.add(ident)
                row = dict(
                    id=ident,
                    parent_id=ident,
                    condition_id=cell,
                    engine=voice["engine"],
                    voice_family=voice["voice_family"],
                    seed=SEED[role] + 12 * pos + i,
                )
                if cell == "PARTIAL":
                    row.update(
                        partial_family=("MERO", "VOSEN")[pos % 2],
                        truncation="after the consonant following the stressed vowel; remaining segments omitted",
                    )
                rows.append(row)
        secrets.SystemRandom().shuffle(rows)
        require(len(rows) == ROWS[role], "design size")
        folder = a.private / role
        folder.mkdir(mode=0o700, parents=True)
        batch_id = "g1-20261201-" + role + "-04"
        save(
            folder / "design.json",
            dict(
                schema="kws-final-ipa-design-v1",
                role=role,
                batch_id=batch_id,
                open_phones=open_phones,
                rows=rows,
                **frozen,
            ),
        )
        commitments[role] = dict(
            batch_id=batch_id, design_sha256=sha(folder / "design.json"), planned=len(rows)
        )
    save(
        a.registration,
        dict(
            schema="kws-g1-source-registration-v4",
            preregistered=commitments,
            training_authority=False,
            historical_pcm_count=len(used),
            **frozen,
        ),
    )
    print(sha(a.registration))


def render(a):
    import numpy as np
    from scipy.signal import resample_poly

    native.checked(a.registration, a.registration_sha256)
    reg = read(a.registration)
    inv = inventory()
    role = a.role
    root = a.private / role
    require(
        reg["source_files"] == bindings() and reg["schema"] == "kws-g1-source-registration-v4",
        "source changed after enrollment",
    )
    blocked = history(a.history)
    native.checked(a.history, reg["historical_pcm_sha256"])
    require(len(blocked) == reg["historical_pcm_count"], "history size")
    if role == BLIND:
        blocked.update(verify_blind_lock(reg, a.calibration_dir, a.lock_sha256))
        require(
            read(a.calibration_dir / "CALIBRATION.json")["source_registration_sha256"]
            == a.registration_sha256,
            "calibration registration",
        )
    else:
        require(a.calibration_dir is None and a.lock_sha256 is None, "unexpected blind lock")
    commitment = reg["preregistered"][role]
    native.checked(root / "design.json", commitment["design_sha256"])
    d = read(root / "design.json")
    require(
        d["role"] == role
        and len(d["rows"]) == commitment["planned"] == ROWS[role]
        and d["batch_id"] == commitment["batch_id"]
        and all(
            d[k] == reg[k]
            for k in (
                "source_files",
                "worker_sha256",
                "scorer_sha256",
                "protocol_sha256",
                "historical_pcm_sha256",
            )
        ),
        "design identity",
    )
    view = [r for r in inv["sources"] if r["role"] == role]
    voices = {r["voice_family"]: r for r in view}
    engines = read(BASE / "inventory.json")["engines"]
    make = {}
    for e in SHAPE[role]:
        sources = [r for r in view if r["engine"] == e]
        if e == "espeak-ng-formant":
            make[e] = formant(sources, engines[e], native.checked)
        elif e == "flite-clustergen":
            inputs = read(HERE / "open.json")
            phrases = [
                x for x in flite_events.PHRASES if x not in ("hey pass two", "tall cats nap")
            ] + inputs["flite_phrases"]
            make[e] = create_flite(
                sources,
                a.assets,
                engines[e],
                inputs["flite_additions"],
                phrases,
                flite_events,
                native.FLITE_LIB,
                native.checked,
            )
        else:
            make[e] = native.piper_neural(sources, engines[e], a.assets)
    controls = root / "controls"
    controls.mkdir(mode=0o700)
    blind = controls / "blind"
    blind.mkdir(mode=0o700)
    events = controls / "native-events"
    events.mkdir(mode=0o700)
    table = cells(role)
    rows = []
    libc = ctypes.CDLL(None)
    libc.srand.argtypes = [ctypes.c_uint]
    for row in d["rows"]:
        i = row["id"]
        engine = row["engine"]
        src = voices[row["voice_family"]]
        require(src["engine"] == engine, "source binding")
        key = (
            row["partial_family"] + "_partial"
            if row["condition_id"] == "PARTIAL"
            else row["condition_id"]
        )
        cell = table[key]
        seed = row["seed"]
        save(
            controls / (i + ".started.json"), dict(attempt=1, design_sha256=commitment["design_sha256"])
        )
        libc.srand(seed)
        output = make[engine](src, cell, seed)
        audio, rate = output[:2]
        factor = math.gcd(rate, 16000)
        x = resample_poly(audio, 16000 // factor, rate // factor)
        require(640 <= len(x) <= 160000 and np.isfinite(x).all() and np.any(x), "invalid native PCM")
        pcm = np.rint(np.clip(x, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
        ph = hashlib.sha256(pcm).hexdigest()
        require(ph not in blocked, "duplicate or historical PCM")
        blocked.add(ph)
        if engine == "espeak-ng-formant":
            witness = output[2]
            encoded = "".join(t["phone"] for t in witness if not t["phone"].startswith("_"))
            require(encoded == cell[1][2:-2].replace(" ", ""), "same-call source phonemes")
            save(events / (i + ".json"), dict(pcm_sha256=ph, espeak_events=witness, input=cell[1]))
        elif engine == "flite-clustergen":
            save(events / (i + ".json"), dict(pcm_sha256=ph, flite_events=output[2]))
        f = blind / (i + ".wav")
        with wave.open(str(f), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(pcm)
        r = dict(id=i, samples=len(pcm) // 2, pcm_sha256=ph, wav_sha256=sha(f))
        save(controls / (i + ".returned.json"), r)
        rows.append(r)
    secrets.SystemRandom().shuffle(rows)
    save(blind / "manifest.json", dict(schema=1, sample_rate=16000, rows=rows))
    print(len(rows), sha(blind / "manifest.json"))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    reg = sub.add_parser("register")
    run = sub.add_parser("render")
    for cmd in (reg, run):
        for name in ("private", "registration", "history"):
            cmd.add_argument("--" + name, type=Path, required=True)
    reg.add_argument("--registry", type=Path, required=True)
    for name in ("worker", "scorer"):
        reg.add_argument("--" + name, required=True)
    run.add_argument("--role", choices=ROLES, required=True)
    run.add_argument("--assets", type=Path, required=True)
    run.add_argument("--registration-sha256", required=True)
    run.add_argument("--lock-sha256")
    run.add_argument("--calibration-dir", type=Path)
    args = p.parse_args()
    (register if args.op == "register" else render)(args)


if __name__ == "__main__":
    main()
