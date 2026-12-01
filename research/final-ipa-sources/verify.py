"""Verify the registered split from metadata only. Never open study recordings."""
import json
from pathlib import Path

from enroll import CELLS, HERE, INVENTORY, sha

AUTOMATION = HERE.parents[1] / "automation"


def read(path):
    return json.loads(path.read_bytes())


def verify(inventory, piper_config, commitments):
    cfg_path = AUTOMATION / "english_v6_b22_panels/piper-config.json"
    engine = inventory["engines"]["piper-libritts-high"]
    if sha(cfg_path) != engine["config_sha256"] or piper_config["num_speakers"] != 904:
        raise ValueError("Piper config identity")
    panel = AUTOMATION / "english_v6_b27_panels"
    ancestry, assessment = read(panel / "ancestry.json"), read(panel / "assessment.json")
    blocked = set(ancestry["synthetic_excluded_people"]) | set(ancestry["canonical_people"])
    for role in ("primary", "replication"):
        blocked.update(assessment[role]["natural"]["speakers"])
        blocked.update(p[1:] for p in assessment[role]["synthetic"]["speaker_id_map"].values())
    indices = set(range(58)) | set(range(400, 508))
    rows = inventory["sources"]
    expected = {"scorer_calibration": {"espeak-ng-formant": 3, "flite-clustergen": 3},
                "scorer_blind": {"espeak-ng-formant": 6, "piper-libritts-high": 6}}
    if len({r["voice_family"] for r in rows}) != 18 or len({r["source_parent"] for r in rows}) != 18:
        raise ValueError("shared voice parent")
    if any(r["clone_reference_parents"] or r["voice_family"] != r["source_parent"] for r in rows):
        raise ValueError("unexpected reference or alias")
    for role, target in expected.items():
        selected = [r for r in rows if r["role"] == role]
        counts = {e: sum(r["engine"] == e for r in selected) for e in {r["engine"] for r in selected}}
        if counts != target:
            raise ValueError("engine role counts")
    for r in rows:
        if r["engine"] == "piper-libritts-high":
            person = r["source_parent"].removeprefix("libri-speaker:")
            if person in blocked or r["voice"] in indices or piper_config["speaker_id_map"]["p" + person] != r["voice"]:
                raise ValueError("Piper historical exposure or speaker alias")
    files = {name: sha(HERE / name) for name in ("inventory.json", "cells.json", "enroll.py", "render.py")}
    if files != commitments["source_files"]:
        raise ValueError("changed registered source files")
    return {role: sum(target.values()) for role, target in expected.items()}


if __name__ == "__main__":
    counts = verify(read(INVENTORY), read(AUTOMATION / "english_v6_b22_panels/piper-config.json"),
                    read(HERE / "registration.json"))
    print(json.dumps(counts, sort_keys=True))
