"""Enroll or render a single prospectively registered third-round synthetic cohort."""
import argparse
from collections import Counter
import ctypes
import hashlib
import json
import math
from pathlib import Path
import secrets
import sys
import wave

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "iteration2"), str(ROOT)]
import batch as previous
import render as first
from enroll import sha, save
from verify import AUTOMATION

ROLES, ROWS, SHAPE = previous.ROLES, previous.ROWS, previous.SHAPE
read, require = previous.read, previous.require
ENGINES = ("espeak-ng-formant", "flite-clustergen", "piper-libritts-high")
FILES = ("inventory.json", "open.json", "study.py", "espeak_events.py", "flite_events.py")
SEEDS = dict(zip(ROLES, (5201000, 6201000)))


def file_pins():
    return {name: sha(HERE / name) for name in FILES}


def validate(inventory):
    require(inventory["history_inventory_sha256"] == {
        name: sha(ROOT / name) for name in ("inventory.json", "iteration2/inventory.json")
    }, "prior inventory digests")
    require(all(sha(ROOT / name) == pin for name, pin in inventory["prior_code_sha256"].items()),
            "inherited execution code")
    historical = [read(ROOT / name) for name in inventory["history_inventory_sha256"]]
    old_rows = [row for inv in historical for row in inv["sources"]]
    parents = {r["source_parent"] for r in old_rows} | {"espeak-ng-definition:f3", "espeak-ng-definition:m3"}
    old_assets = {r["asset_sha256"] for r in old_rows if r["engine"] != ENGINES[2]}
    rows = inventory["sources"]
    new_assets = [r["asset_sha256"] for r in rows if r["engine"] != ENGINES[2]]
    require(len(rows) == len({r["source_parent"] for r in rows}) == 18
            and not parents.intersection(r["source_parent"] for r in rows)
            and len(new_assets) == len(set(new_assets)) and old_assets.isdisjoint(new_assets)
            and all(r["source_parent"] == r["voice_family"] and not r["clone_reference_parents"] for r in rows),
            "previous or aliased voice parent")
    require(all(Counter(r["engine"] for r in rows if r["role"] == role) == shape
                for role, shape in SHAPE.items()), "source cohort shape")
    import importlib.util
    spec = importlib.util.spec_from_file_location("legacy_voice_recipe", AUTOMATION / "english_synthetic192_recipe.py")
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
        if row["engine"] == ENGINES[2]:
            sid = row["source_parent"].removeprefix("libri-speaker:")
            require(sid not in people and name not in indices and cfg.get("p"+sid) == name,
                    "Piper person or index exposure")
        elif row["engine"] == ENGINES[1]:
            require(row["source_parent"] == "cmu-arctic:" + name
                    and row["asset_path"] == f"cmu_us_{name}.flitevox", "Flite identity")
        else:
            require(row["source_parent"] == "espeak-ng-definition:" + name
                    and row["asset_path"] == f"espeak-ng-data/voices/!v/{name}", "eSpeak identity")
    import flite_events
    actual = {" ".join(x.rstrip("01") for x in flite_events.phones(text)) for text in flite_events.PHRASES}
    require(actual == {cell[2] for cell in cells(ROLES[0]).values()}, "Flite addendum coverage")
    legacy_open = [read(ROOT / name) for name in ("cells.json", "iteration2/open-conditions.json")]
    all_open = [v[0] for data in [*legacy_open, read(HERE / "open.json")] for role in ROLES for v in data[role].values()]
    require(len(all_open) == len(set(all_open)) == 12, "open utterance reuse")


def cells(role):
    original = read(ROOT / "cells.json")
    return {**original["named"], **original["common"],
            **read(ROOT / "iteration2/open-conditions.json")["common"], **read(HERE / "open.json")[role]}


def register(args):
    inv = read(HERE / "inventory.json")
    validate(inv)
    registry = read(args.registry)
    canonical = ROOT.parent / "aligned-ipa-v2/protocol.json"
    require(registry.get("schema") == "kws-acoustic-ipa-protocol-v3" and
            sha(canonical) == "af2335badef6cc17eb68e576c83fb058394e34b3e2ebd4b170eaddfe70b22b28" and
            registry["canonical_scoring"] == "kws-aligned-ipa-protocol-v2" and
            registry["historical_pcm_sha256"] == sha(args.history) and
            registry["historical_pcm_count"] == len(read(args.history)), "canonical protocol or history")
    protocol = read(canonical)
    named = read(ROOT / "cells.json")["named"]
    require(protocol["phones"] == {k: v[0] for k, v in named.items()} and
            set(protocol["open"]) == {"OPEN_PLAIN", "OPEN_HEY", "HEY", "PARTIAL"}, "scorer codec")
    history = read(args.history)
    require(history == sorted(set(history)) and previous.pins(*history, args.worker, args.scorer), "source pins")
    require(not args.registration.exists() and not any((args.private / role / "design.json").exists()
                                                      for role in ROLES), "existing registration")
    pins = dict(worker_sha256=args.worker, scorer_sha256=args.scorer, protocol_sha256=sha(args.registry),
                historical_pcm_sha256=sha(args.history), source_files=file_pins())
    commitments = {}
    for role in ROLES:
        specs = cells(role)
        variants = {k: [specs[k][0]] for k in ("OPEN_HEY", "OPEN_PLAIN", "HEY")}
        variants["PARTIAL"] = [specs[k+"_partial"][0] for k in ("MERO", "VOSEN")]
        rows = []
        for pos, voice in enumerate(r for r in inv["sources"] if r["role"] == role):
            for i, cell in enumerate([*protocol["phones"], *protocol["open"]]):
                ident = secrets.token_hex(16)
                row = dict(id=ident, parent_id=ident, condition_id=cell, engine=voice["engine"],
                           voice_family=voice["voice_family"], seed=SEEDS[role]+12*pos+i)
                if cell == "PARTIAL":
                    row.update(partial_family=("MERO","VOSEN")[pos % 2],
                               truncation="after the consonant following the stressed vowel; remaining segments omitted")
                rows.append(row)
        secrets.SystemRandom().shuffle(rows)
        directory = args.private / role
        directory.mkdir(mode=0o700, parents=True)
        batch = "g1-20261201-" + role + "-03"
        file = directory / "design.json"
        save(file, dict(schema="kws-final-ipa-design-v1", role=role, batch_id=batch, open_phones=variants,
                        rows=rows, **pins))
        commitments[role] = dict(batch_id=batch, design_sha256=sha(file), planned=len(rows))
    save(args.registration, dict(schema="kws-g1-source-registration-v3", preregistered=commitments,
                                 historical_pcm_count=len(history), training_authority=False, **pins))


def render(args):
    import numpy as np
    from scipy.signal import resample_poly
    from espeak_events import formant
    from flite_events import parameter_voices
    reg = read(args.registration)
    first.checked(args.registration, args.registration_sha256)
    require(reg["source_files"] == file_pins(), "changed source registry")
    record = reg["preregistered"][args.role]
    directory = args.private / args.role
    first.checked(directory / "design.json", record["design_sha256"])
    first.checked(args.history, reg["historical_pcm_sha256"])
    blocked = set(read(args.history))
    require(len(blocked) == reg["historical_pcm_count"], "historical exclusions")
    if args.role == ROLES[1]:
        blocked.update(previous.verify_blind_lock(reg, args.calibration_dir, args.lock_sha256))
        require(read(args.calibration_dir / "CALIBRATION.json")["source_registration_sha256"] == args.registration_sha256,
                "calibration source binding")
    design = read(directory / "design.json")
    require(design["role"] == args.role and design["batch_id"] == record["batch_id"] and
            all(design[k] == reg[k] for k in ("source_files","worker_sha256","protocol_sha256","scorer_sha256","historical_pcm_sha256"))
            and len(design["rows"]) == record["planned"] == ROWS[args.role], "committed source design")
    inv = read(HERE / "inventory.json")
    validate(inv)
    voices = {r["voice_family"]: r for r in inv["sources"] if r["role"] == args.role}
    settings = read(ROOT / "inventory.json")["engines"]
    renderers = {}
    for engine in SHAPE[args.role]:
        group = [row for row in voices.values() if row["engine"] == engine]
        if engine == ENGINES[0]:
            renderers[engine] = formant(group, settings[engine], first.checked)
        elif engine == ENGINES[1]:
            renderers[engine] = parameter_voices(group, settings[engine], args.assets, first.FLITE_LIB, first.checked)
        else:
            renderers[engine] = first.piper_neural(group, settings[engine], args.assets)
    source = cells(args.role)
    controls = directory / "controls"
    controls.mkdir(mode=0o700, exist_ok=False)
    blind = controls / "blind"
    blind.mkdir(mode=0o700)
    events = controls / "native-events"
    events.mkdir(mode=0o700)
    libc = ctypes.CDLL(None)
    libc.srand.argtypes = [ctypes.c_uint]
    records = []
    for row in design["rows"]:
        ident, seed = row["id"], row["seed"]
        condition = row["partial_family"]+"_partial" if row["condition_id"] == "PARTIAL" else row["condition_id"]
        cell = source[condition]
        engine = row["engine"]
        save(controls/(ident+".started.json"), {"attempt":1, "design_sha256":record["design_sha256"]})
        libc.srand(seed)
        result = renderers[engine](voices[row["voice_family"]], cell, seed)
        samples, rate = result[:2]
        gcd = math.gcd(rate, 16000)
        data = resample_poly(samples, 16000//gcd, rate//gcd)
        require(640 <= len(data) <= 160000 and np.isfinite(data).all() and np.any(data), "invalid native waveform")
        pcm = np.rint(np.clip(data, -1, 32767/32768)*32768).astype("<i2").tobytes()
        digest = hashlib.sha256(pcm).hexdigest()
        require(digest not in blocked, "PCM overlap")
        blocked.add(digest)
        if engine == ENGINES[0]:
            phones = [event["phone"].lstrip("'") for event in result[2]]
            if condition in ("VOSEN","BOSEN_S","VOZEN","BOSEN_Z"):
                want = "s" if condition in ("VOSEN","BOSEN_S") else "z"
                require(want in phones and ("z" if want == "s" else "s") not in phones,
                        "native s/z differs from registered source input")
            save(events/(ident+".json"), dict(pcm_sha256=digest, espeak_events=result[2], input=cell[1]))
        elif engine == ENGINES[1]:
            save(events/(ident+".json"), dict(pcm_sha256=digest, flite_events=result[2]))
        wav = blind / (ident+".wav")
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1,2,16000,0,"NONE","not compressed"))
            stream.writeframes(pcm)
        returned = dict(id=ident, samples=len(pcm)//2, pcm_sha256=digest, wav_sha256=sha(wav))
        save(controls/(ident+".returned.json"), returned)
        records.append(returned)
    secrets.SystemRandom().shuffle(records)
    save(blind/"manifest.json", dict(schema=1, sample_rate=16000, rows=records))
    print(len(records), sha(blind/"manifest.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for op in ("register", "render"):
        cli = commands.add_parser(op)
        for name in ("registration", "history", "private"):
            cli.add_argument("--"+name, type=Path, required=True)
        if op == "register":
            cli.add_argument("--registry", type=Path, required=True)
            cli.add_argument("--scorer", required=True)
            cli.add_argument("--worker", required=True)
        else:
            cli.add_argument("--role", choices=ROLES, required=True)
            cli.add_argument("--assets", type=Path, required=True)
            cli.add_argument("--registration-sha256", required=True)
            cli.add_argument("--calibration-dir", type=Path)
            cli.add_argument("--lock-sha256")
    args = parser.parse_args()
    (register if args.command == "register" else render)(args)


if __name__ == "__main__":
    main()
