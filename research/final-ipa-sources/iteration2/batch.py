"""Register and render the second, family-disjoint paired synthetic study."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import secrets
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from enroll import save, sha
from verify import AUTOMATION

INVENTORY = HERE / "inventory.json"
OPEN_CELLS = HERE / "open-conditions.json"
ROLES = ("scorer_calibration", "scorer_blind")
SHAPE = {
    ROLES[0]: {"espeak-ng-formant": 3, "flite-clustergen": 3},
    ROLES[1]: {"espeak-ng-formant": 6, "piper-libritts-high": 6},
}
ROWS = {ROLES[0]: 72, ROLES[1]: 144}
SEEDS = {ROLES[0]: 3201000, ROLES[1]: 4201000}


def read(path):
    return json.loads(path.read_bytes())


def canonical_hash(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def pins(*values):
    return all(isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) for x in values)


def validate_sources(inventory):
    previous = read(HERE.parent / "inventory.json")
    require(inventory["previous_inventory_sha256"] == sha(HERE.parent / "inventory.json")
            and inventory["previous_cells_sha256"] == sha(HERE.parent / "cells.json"), "historical definition")
    require(inventory["source_runtime_sha256"] == {p: sha(HERE.parent / p) for p in ("enroll.py", "render.py")},
            "changed imported source module")
    rows = inventory["sources"]
    parents = {r["source_parent"] for r in rows}
    excluded = {r["source_parent"] for r in previous["sources"]} | {
        "espeak-ng-definition:f3", "espeak-ng-definition:m3"}
    require(len(rows) == len(parents) == 18 and parents.isdisjoint(excluded)
            and all(not r["clone_reference_parents"] and r["voice_family"] == r["source_parent"] for r in rows),
            "fresh unblended voice parents")
    require(all(Counter(r["engine"] for r in rows if r["role"] == role) == counts
                for role, counts in SHAPE.items()), "engine split")
    # Reuse the published historical split rules, plus every source in round one.
    cfg = read(AUTOMATION / "english_v6_b22_panels/piper-config.json")
    prior = read(AUTOMATION / "english_v6_b27_panels/ancestry.json")
    panel = read(AUTOMATION / "english_v6_b27_panels/assessment.json")
    excluded_people = set(prior["synthetic_excluded_people"]) | set(prior["canonical_people"])
    for side in ("primary", "replication"):
        excluded_people.update(panel[side]["natural"]["speakers"])
        excluded_people.update(x[1:] for x in panel[side]["synthetic"]["speaker_id_map"].values())
    for r in rows:
        require(pins(r["asset_sha256"]), "asset digest")
        if r["engine"] == "piper-libritts-high":
            sid = r["source_parent"].removeprefix("libri-speaker:")
            require(sid not in excluded_people and r["voice"] not in set(range(58)) | set(range(400, 508))
                    and cfg["speaker_id_map"].get("p" + sid) == r["voice"], "Piper speaker alias or exposure")
    open_cells = read(OPEN_CELLS)
    previous_cells = read(HERE.parent / "cells.json")
    new_open = [spec[0] for role in ROLES for spec in open_cells[role].values()]
    old_open = {spec[0] for role in ROLES for spec in previous_cells[role].values()}
    require(len(new_open) == len(set(new_open)) == 4 and set(new_open).isdisjoint(old_open), "overlapping open text")


def cells_for(role):
    old = read(HERE.parent / "cells.json")
    new = read(OPEN_CELLS)
    return {**old["named"], **old["common"], **new["common"], **new[role]}


def source_files():
    return {p: sha(HERE / p) for p in ("inventory.json", "open-conditions.json", "batch.py", "synthesize.py")}


def enroll(role, registry_path, scorer_sha, worker_sha, exclusion_digest, output):
    require(pins(scorer_sha, worker_sha, exclusion_digest), "scorer, observer and PCM exclusions must be pinned")
    inv = read(INVENTORY)
    validate_sources(inv)
    registry = read(registry_path)
    cells = cells_for(role)
    require(all(cells[k][0] == v for k, v in registry["phones"].items())
            and len(registry["phones"]) == 8 and set(registry["open"]) == {"OPEN_PLAIN","OPEN_HEY","HEY","PARTIAL"},
            "scorer / render codec alignment")
    sources = [r for r in inv["sources"] if r["role"] == role]
    rows = []
    for group, voice in enumerate(sources):
        for cell, condition in enumerate([*registry["phones"], *registry["open"]]):
            nonce = secrets.token_hex(16)
            row = {"id": nonce, "condition_id": condition, "parent_id": nonce, "engine": voice["engine"],
                   "voice_family": voice["voice_family"], "seed": SEEDS[role] + group * 12 + cell}
            if condition == "PARTIAL":
                row.update(partial_family=("MERO","VOSEN")[group % 2],
                           truncation="after the first consonant following the stressed name vowel, before the final vowel")
            rows.append(row)
    secrets.SystemRandom().shuffle(rows)
    open_phones = {k:[cells[k][0]] for k in ("OPEN_HEY","OPEN_PLAIN","HEY")}
    open_phones["PARTIAL"] = [cells[k][0] for k in ("MERO_partial","VOSEN_partial")]
    output.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    save(output, {"schema": "kws-final-ipa-design-v1", "batch_id": f"aligned-ipa-20261201-{role}-02",
                  "role": role, "protocol_sha256": sha(registry_path), "scorer_sha256": scorer_sha,
                  "worker_sha256": worker_sha, "historical_pcm_sha256": exclusion_digest,
                  "source_files": source_files(), "open_phones": open_phones, "rows": rows})
    return {"batch_id": read(output)["batch_id"], "design_sha256": sha(output), "planned": len(rows)}


def register(registry, scorer, observer, history, private, registration):
    require(not registration.exists(), "registration exists")
    commitments = {role: enroll(role, registry, scorer, observer, sha(history), private / role / "design.json")
                   for role in ROLES}
    save(registration, {"schema":"kws-aligned-ipa-source-registration-v2", "preregistered":commitments,
                       "protocol_sha256":sha(registry), "scorer_sha256":scorer, "worker_sha256":observer,
                       "historical_pcm_sha256":sha(history), "historical_pcm_count":len(read(history)),
                       "source_files":source_files(), "training_authority":False,
                       "scope":"Reserve both complete private designs before the first new source call. Paired replay of v1 and v2 scorers on the same newly synthesized calibration waveforms is diagnostic only. Only the newly frozen v2 scorer and its successful lock can release the registered 144 blind waveforms."})


def verify_blind_lock(registration, calibration_dir, lock_pin):
    require(calibration_dir is not None and pins(lock_pin), "blind generation requires successful calibrated threshold lock")
    cal = read(calibration_dir / "CALIBRATION.json")
    lock = read(calibration_dir / "THRESHOLDS.json")
    cohort = registration["preregistered"][ROLES[0]]
    require(cal.get("passed") is True and cal.get("role") == ROLES[0] and cal.get("planned_rows") == 72
            and cal.get("receipt_count") == 288 and cal.get("design_sha256") == cohort["design_sha256"]
            and lock.get("calibration_design_sha256") == cohort["design_sha256"]
            and all(cal[k] == registration[k] == lock[k] for k in ("protocol_sha256","scorer_sha256"))
            and cal.get("batch_id") == lock.get("batch_id") == cohort["batch_id"]
            and cal.get("worker_sha256") == lock.get("worker_sha256") == registration["worker_sha256"]
            and lock.get("thresholds") is not None and canonical_hash(lock) == lock_pin, "blind calibration evidence binding")
    calibration_pcm = lock["pcm"]
    require(len(calibration_pcm) == len(set(calibration_pcm)) == 72 and pins(*calibration_pcm),
            "calibration PCM roster")
    return set(calibration_pcm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="op", required=True)
    p = commands.add_parser("register")
    for name in ("registry","history","private","registration"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("scorer","observer"):
        p.add_argument("--"+name, required=True)
    p = commands.add_parser("render")
    p.add_argument("--role", choices=ROLES, required=True)
    for name in ("registration","private","history","assets"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--registration-sha256", required=True)
    p.add_argument("--calibration-dir", type=Path)
    p.add_argument("--lock-sha256")
    args = parser.parse_args()
    if args.op == "register":
        register(args.registry,args.scorer,args.observer,args.history,args.private,args.registration)
    else:
        from synthesize import render
        render(args)


if __name__ == "__main__":
    main()
