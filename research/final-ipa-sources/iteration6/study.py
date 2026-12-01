"""Enroll and render the sixth 72/144 G1 study after its scorer and full exposure history freeze."""

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import re
import math
import os
from pathlib import Path
import secrets
import sys
import wave

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(BASE / "iteration4"),
    str(BASE / "iteration3"),
    str(BASE / "iteration2"),
    str(BASE),
]
import render as native
from iteration4.study import verify_source_identities
from enroll import save, sha
from batch import ROLES, ROWS, SHAPE, read, require, pins, canonical_hash
import flite_events
from espeak_events import formant
from flite_native import create as create_flite

CAL, BLIND = ROLES
SEED = {CAL: 11201000, BLIND: 12201000}
EXPOSURE_BASELINE = "bd7e2b2a810477e886eb95975206a9881fff2838a195841ca37af462583b33bf"
CHALLENGE_DESIGN = "28a71683693e5c2f3d5483a83b3d58b63a9672882ecb9efad6d54eca78ca3824"
CHALLENGE_ID_SET = "2e564aa5d18ea08fe9cdf73b87f928443978d708947c8450e66c78184e99efc1"
SOURCE_FILES = [
    "iteration6/study.py",
    "iteration6/inventory.json",
    "iteration6/open.json",
    "iteration6/asset-preflight.json",
    "iteration4b/study.py",
    "iteration4b/inventory.json",
    "iteration4b/open.json",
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
    files["inventory.json"] = files["iteration6/inventory.json"]
    return files


def cells(role):
    original = read(BASE / "cells.json")
    return {
        **original["named"],
        **original["common"],
        **read(BASE / "iteration2/open-conditions.json")["common"],
        **read(HERE / "open.json")[role],
    }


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
        len(prior) == 90
        and len(rows) == len({r["source_parent"] for r in rows}) == 18
        and not (prior | set(data["additional_excluded_parent_ids"])).intersection(r["source_parent"] for r in rows)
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
        read(BASE / "iteration4/open.json"),
        read(BASE / "iteration4b/open.json"),
        read(HERE / "open.json"),
    ]
    open_strings = [cell[0] for obj in historic_open for role in ROLES for cell in obj[role].values()]
    require(len(set(open_strings)) == len(open_strings) == 24, "fresh open prompts")
    return data


def history(path, known, challenge):
    require(sha(known) == EXPOSURE_BASELINE, "known 8154-PCM exposure snapshot digest")
    baseline = read(known)
    require(
        baseline == sorted(set(baseline)) and len(baseline) == 8154 and pins(*baseline),
        "known PCM snapshot",
    )
    manifest = read(challenge)
    require(manifest.get("schema") == 1 and manifest.get("sample_rate") == 16000, "challenge PCM format")
    rows = manifest["rows"]
    ids = sorted(row["id"] for row in rows)
    roster_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    require(
        len(ids) == len(set(ids)) == 36
        and all(re.fullmatch("[0-9a-f]{32}", i) for i in ids)
        and roster_hash == CHALLENGE_ID_SET,
        "challenge identities differ from frozen source design",
    )
    require(
        all(
            isinstance(row["samples"], int)
            and row["samples"] > 0
            and pins(row["wav_sha256"], row["pcm_sha256"])
            for row in rows
        ),
        "invalid challenge WAV or PCM receipt",
    )
    extra = {row["pcm_sha256"] for row in rows}
    require(
        len(extra) == 36 and extra.isdisjoint(baseline), "challenge PCM repeated or previously exposed"
    )
    union = set(baseline) | extra
    require(
        read(path) == sorted(union) and len(union) == 8190,
        "history must equal the 8154+36 exact PCM union",
    )
    return union


def verify_registry(protocol, prefix_sha, worker, scorer):
    require(
        pins(worker, scorer) and protocol.get("worker_sha256") == worker
        and protocol.get("prior_exposure_sha256") == prefix_sha == EXPOSURE_BASELINE
        and protocol.get("prior_exposure_count") == 8154
        and protocol.get("development_challenge_design_sha256") == CHALLENGE_DESIGN
        and protocol.get("development_challenge_ids_sha256") == CHALLENGE_ID_SET,
        "sixth frozen protocol, native worker, prior exposure, or challenge mismatch",
    )


def register(a):
    inv = inventory()
    used = history(a.history, a.history_prefix, a.development_challenge_manifest)
    canonical = read(BASE.parent / "aligned-ipa-v2/protocol.json")
    registry = read(a.registry)
    verify_registry(registry, sha(a.history_prefix), a.worker, a.scorer)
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
        history_prefix_file_sha256=EXPOSURE_BASELINE,
        history_prefix_count=8154,
        development_challenge_manifest_sha256=sha(a.development_challenge_manifest),
        development_challenge_pcm_count=36,
        development_challenge_design_sha256=CHALLENGE_DESIGN,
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
        batch_id = "g1-20261201-" + role + "-06"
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
            schema="kws-g1-source-registration-v6",
            preregistered=commitments,
            training_authority=False,
            historical_pcm_count=len(used),
            **frozen,
        ),
    )
    print(sha(a.registration))


def verify_blind_lock(reg, calibration_dir, lock_pin, cal_root=None):
    require(calibration_dir is not None and cal_root is not None and pins(lock_pin),
            "blind generation requires a positive registered calibration")
    cal = read(calibration_dir / "CALIBRATION.json")
    lock = read(calibration_dir / "THRESHOLDS.json")
    cohort = reg["preregistered"][CAL]
    design_path = cal_root / "design.json"
    require(sha(design_path) == cohort["design_sha256"], "registered calibration design")
    design = read(design_path)
    require(cohort["planned"] == 72 and design["role"] == CAL
            and design["batch_id"] == cohort["batch_id"] == cal["batch_id"]
            and cal["design_sha256"] == lock["calibration_design_sha256"] == cohort["design_sha256"],
            "calibration batch and design")
    require(cal["schema"] == "kws-composite-calibration-v6" and lock["schema"] == "kws-sixth-calibration-v1"
            and cal["passed"] is True and cal["role"] == CAL and cal["planned_rows"] == 72
            and cal["receipt_count"] == 288 and cal["counts"] == lock["counts"]
            and canonical_hash(lock) == lock_pin
            and isinstance(lock["thresholds"], dict) and len(lock["thresholds"]) == 8,
            "sixth calibration result or supplied canonical threshold pin")
    require(all(cal[k] == reg[k] == lock[k] for k in ("scorer_sha256", "protocol_sha256", "worker_sha256"))
            and lock["scorer"] == reg["scorer_sha256"]
            and lock["historical_pcm_sha256"] == reg["historical_pcm_sha256"]
            and pins(lock["receipt_set_sha256"], lock["anonymous_sha256"])
            and cal["receipt_set_sha256"] == lock["receipt_set_sha256"]
            and cal["anonymous_sha256"] == lock["anonymous_sha256"], "calibration evidence bindings")
    rows = read(cal_root / "controls/blind/manifest.json")["rows"]
    ids, pcm = sorted(r["id"] for r in rows), sorted(r["pcm_sha256"] for r in rows)
    require(len(rows) == len(set(ids)) == len(set(pcm)) == 72 and pins(*pcm)
            and ids == lock["ids"] == sorted(r["id"] for r in design["rows"])
            and pcm == lock["pcm"], "fresh calibration PCM roster")
    return set(pcm)


def render(a):
    import numpy as np
    from scipy.signal import resample_poly

    native.checked(a.registration, a.registration_sha256)
    reg = read(a.registration)
    inv = inventory()
    role = a.role
    root = a.private / role
    require(
        reg["source_files"] == bindings() and reg["schema"] == "kws-g1-source-registration-v6",
        "source changed after enrollment",
    )
    require(
        reg["history_prefix_file_sha256"] == EXPOSURE_BASELINE
        and reg["history_prefix_count"] == 8154
        and reg["development_challenge_design_sha256"] == CHALLENGE_DESIGN
        and reg["development_challenge_pcm_count"] == 36,
        "registration differs from sixth source challenge",
    )
    native.checked(a.development_challenge_manifest, reg["development_challenge_manifest_sha256"])
    blocked = history(a.history, a.history_prefix, a.development_challenge_manifest)
    native.checked(a.history, reg["historical_pcm_sha256"])
    require(len(blocked) == reg["historical_pcm_count"], "history size")
    if role == BLIND:
        blocked.update(verify_blind_lock(reg, a.calibration_dir, a.lock_sha256, a.private / CAL))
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
        for name in ("private", "registration", "history", "development-challenge-manifest"):
            cmd.add_argument("--" + name, type=Path, required=True)
    for cmd in (reg, run):
        cmd.add_argument(
            "--history-prefix", "--known-history", dest="history_prefix", type=Path, required=True
        )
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
