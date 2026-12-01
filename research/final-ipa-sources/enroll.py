"""Create a fresh confidential G1 design before rendering; print its public commitment."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import secrets

HERE = Path(__file__).resolve().parent
INVENTORY = HERE / "inventory.json"
CELLS = HERE / "cells.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    path.chmod(0o600)


def enroll(role, registry, scorer_sha256, worker_sha256, output):
    if any(not re.fullmatch(r"[a-f0-9]{64}", digest) for digest in (scorer_sha256, worker_sha256)):
        raise ValueError("scorer and anonymous worker canonical digest required")
    inventory = json.loads(INVENTORY.read_bytes())
    cells = json.loads(CELLS.read_bytes())
    protocol = json.loads(registry.read_bytes())
    if {k: values[0] for k, values in cells["named"].items()} != protocol["phones"]:
        raise ValueError("source contrasts disagree with the production registry")
    sources = [s for s in inventory["sources"] if s["role"] == role]
    groups = 3 if role == "scorer_calibration" else 6
    counts = {engine: sum(s["engine"] == engine for s in sources) for engine in {s["engine"] for s in sources}}
    families = [s["source_parent"] for s in inventory["sources"]]
    if list(counts.values()) != [groups, groups] or len(families) != len(set(families)):
        raise ValueError("roles, parent isolation or cohort cardinality")
    rows = []
    for group_index, source in enumerate(sources):
        family = "MERO" if group_index % 2 == 0 else "VOSEN"
        for index, condition in enumerate([*cells["named"], *protocol["open"]]):
            ident = secrets.token_hex(16)
            row = {"id": ident, "condition_id": condition, "engine": source["engine"],
                   "voice_family": source["voice_family"], "parent_id": ident,
                   "seed": (1201000 if role == "scorer_calibration" else 2201000) + group_index * 12 + index}
            if condition == "PARTIAL":
                row.update(partial_family=family, truncation="symbolic cut immediately after first stressed name vowel")
            rows.append(row)
    secrets.SystemRandom().shuffle(rows)
    open_phones = {key: [values[0]] for key, values in cells[role].items()}
    open_phones.update(HEY=["heɪ"], PARTIAL=[cells["common"][k][0] for k in ("MERO_partial", "VOSEN_partial")])
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    save(output, {"schema": "kws-final-ipa-design-v1", "batch_id": f"final-ipa-20261201-{role}-01",
                  "role": role, "protocol_sha256": sha(registry), "scorer_sha256": scorer_sha256, "worker_sha256": worker_sha256,
                  "renderer_sha256": sha(HERE / "render.py"), "inventory_sha256": sha(INVENTORY),
                  "cells_sha256": sha(CELLS), "enrollment_code_sha256": sha(Path(__file__)),
                  "open_phones": open_phones, "rows": rows})
    print(sha(output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=["scorer_calibration", "scorer_blind"])
    cli.add_argument("registry", type=Path)
    cli.add_argument("scorer_sha256")
    cli.add_argument("worker_sha256")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    enroll(args.role, args.registry, args.scorer_sha256, args.worker_sha256, args.output)
