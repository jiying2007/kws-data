"""Draft R17: unchanged R13 scoring followed by deterministic acoustic rejection.

score invokes the unchanged R13 scorer for future explicitly authorized input.
augment and rescore read archived evidence only. Neither supplies formal or
training authority. No calibration labels enter the acoustic rejection code.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import guard17

ROOT = Path(__file__).resolve().parent
BASE_PIN = "06596f472ade5eef9527e7335558fe9d3116b435e873b136fd103997d3e7e916"
OBSERVER_CATALOG_PIN = "8babed13d399a0ed1b26edca307d25826adb373417b60c448cbf08fa36149a0d"
BASE_SCHEMA = "kws-contrast-pronunciation-r13-anonymous-v1"
SCHEMA = "kws-contrast-pronunciation-r17-anonymous-v1"
CALIBRATION = "kws-contrast-pronunciation-r17-calibration-v1"
need = guard17.need


def digest(data):
    return sha256(data).hexdigest()


def read(path, expected=None):
    raw = Path(path).read_bytes()
    found = digest(raw)
    need(expected is None or found == expected, "file digest mismatch: " + Path(path).name)
    return json.loads(raw), found


def write(path, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(raw)
        temporary = Path(stream.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_new_bytes(path, raw):
    """Preserve a first result without replacing an existing output."""
    with Path(path).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def fresh_score_paths(output, upstream):
    output, upstream = Path(output), Path(upstream)
    for path in (output, upstream):
        need(not os.path.lexists(path), "refuse to replace existing score output: " + path.name)
    output, upstream = output.resolve(), upstream.resolve()
    need(output != upstream, "upstream and final output paths must differ")
    for path in (Path(output), Path(upstream)):
        need(not os.path.lexists(path), "refuse to replace existing score output: " + path.name)
    output.parent.mkdir(parents=True, exist_ok=True)
    upstream.parent.mkdir(parents=True, exist_ok=True)
    return output, upstream


def model_hash():
    model, pin = read(ROOT / "MODEL.json")
    need(model["upstream"] == BASE_PIN and model["inherited_asset_count"] == 121
         and model["formal_gate_authority"] is False and model["training_authority"] is False,
         "R17 draft identity and authority")
    inherited, _ = read(ROOT / "base13/MODEL.json", BASE_PIN)
    expected_inherited = {"base13/"+k:v for k,v in inherited["files"].items()}
    expected_inherited["base13/MODEL.json"] = BASE_PIN
    expected_catalog = {"base13/observer-weights.json": OBSERVER_CATALOG_PIN}
    need(len(inherited["files"]) == 121 and set(model["files"]) == set(expected_inherited) | set(expected_catalog) | {"guard17.py", "score.py", "POLICY.json"},
         "exact original and added file roster")
    for filename, expected in model["files"].items():
        need(not Path(filename).is_absolute() and ".." not in Path(filename).parts,
             "safe fixed asset name")
        need(filename not in expected_inherited or expected_inherited[filename] == expected,
             "unchanged original file pin")
        need(filename not in expected_catalog or expected_catalog[filename] == expected,
             "exact independent observer catalog pin")
        need(digest((ROOT/filename).read_bytes()) == expected, "model asset mismatch: " + filename)
    need(guard17.policy()["base_model_sha256"] == BASE_PIN, "policy base identity")
    return pin


def thresholds(path, expected, model):
    if path is None:
        need(expected is None, "threshold digest requires threshold file")
        return read(ROOT / "base13/core/weights/r3-cuts.json")
    need(expected is not None, "external thresholds require a fixed exact digest")
    obj, pin = read(path, expected)
    need(obj.get("schema") == CALIBRATION and obj.get("scorer") == model,
         "thresholds belong to this R17 identity")
    cuts = obj["thresholds"]
    need(set(cuts) == set(guard17.policy()["names"]), "complete original eight-name threshold table")
    need(all(type(v) in (int, float) and v in guard17.policy()["grid"] for v in cuts.values()),
         "unchanged original 20-point grid")
    return cuts, pin


def augment_record(record, source_sha, english_dir, english_seal, seal_sha, model):
    import numpy as np
    need(record.get("schema") == BASE_SCHEMA and record.get("model_manifest_sha256") == BASE_PIN,
         "anonymous input belongs to frozen R13")
    need(record.get("english_seal_sha256") == seal_sha,
         "R13 scores and English seal are bound")
    checkpoint = guard17.policy()["english_checkpoint_sha256"]
    need(english_seal.get("checkpoint") == record.get("english_checkpoint_sha256") == checkpoint,
         "frozen English observer identity")
    rows = record["rows"]
    need(bool(rows) and record["n"] == len(rows)
         and len({r["id"] for r in rows}) == len(rows)
         and len({r["pcm_sha256"] for r in rows}) == len(rows), "complete unique anonymous row roster")
    seals = {s["input"]:s for s in english_seal["rows"]}
    need(len(seals) == len(english_seal["rows"]) and set(seals) == {r["pcm_sha256"] for r in rows},
         "English seal exactly covers the scored rows")
    output = []
    for row in rows:
        pcm = row["pcm_sha256"]
        need(re.fullmatch("[0-9a-f]{64}", pcm) is not None, "safe PCM digest")
        need(type(row["samples"]) is int and row["samples"] >= 400, "valid sample count")
        frames = 1 + (row["samples"]-400)//320
        raw = (Path(english_dir)/(pcm+".f32")).read_bytes()
        pin = seals[pcm]
        need(len(raw) == frames*51*4 and row["frames"] == pin["rows"] == frames
             and digest(raw) == row["english_sha256"] == pin["output"], "PCM-bound English tensor and frame geometry")
        z = np.frombuffer(raw, "<f4").reshape(frames, 51)
        need(np.isfinite(z).all(), "finite existing English observations")
        witness = guard17.measurement(row, z)
        output.append(guard17.apply(row, witness))
    return dict(record, schema=SCHEMA, model_manifest_sha256=model,
        upstream_model_sha256=BASE_PIN, upstream_scores_sha256=source_sha,
        upstream_thresholds_sha256=record["thresholds_sha256"], upstream_threshold_source=record["threshold_source"],
        formal_gate_authority=False, training_authority=False,
        development_status="unregistered draft; all retrospective replay is development only",
        rows=output)


def reselect(record, cuts, pin, source):
    output = dict(record, thresholds_sha256=pin, threshold_source=source)
    output["rows"] = []
    for row in record["rows"]:
        updated = dict(row)
        updated["research_decision"] = updated["decision"] = guard17.verdict(row, cuts)
        output["rows"].append(updated)
    return output


def augment(args):
    model = model_hash()
    record, source_sha = read(args.scores, args.scores_sha)
    seal, seal_sha = read(args.english_seal, args.english_seal_sha)
    out = augment_record(record, source_sha, args.english, seal, seal_sha, model)
    if args.thresholds is not None:
        cuts, pin = thresholds(args.thresholds, args.thresholds_sha, model)
        out = reselect(out, cuts, pin, "external-frozen-R17")
    else:
        need(args.thresholds_sha is None, "threshold digest requires threshold file")
        # Preserve each archived cohort's actually recorded cut decisions.
        out["threshold_source"] = "inherited-R13:" + record["threshold_source"]
    write(args.output, out)


def score(args):
    output, upstream_output = fresh_score_paths(args.output, args.upstream_output)
    model = model_hash()
    cuts, pin = thresholds(args.thresholds, args.thresholds_sha, model)
    with tempfile.TemporaryDirectory(prefix="r17-r13-") as temporary:
        intermediate = Path(temporary)/"r13.json"
        command = [sys.executable, "-B", str(ROOT/"base13/score.py"), "score"]
        for name in ("manifest", "audio_dir", "emissions", "middle", "middle_seal", "english", "english_seal", "open_phones",
                     "observer_seal", "native_lock", "manifest_sha", "observer_seal_sha", "middle_seal_sha", "open_phones_sha", "english_seal_sha",
                     "emission_names", "workers"):
            value = getattr(args, name)
            if value is not None:
                command += ["--"+name.replace("_", "-"), str(value)]
        command += ["--output", str(intermediate)]
        try:
            # Inherit stdout/stderr and preserve the first base attempt.
            subprocess.run(command, check=True)
        finally:
            if intermediate.is_file():
                write_new_bytes(upstream_output, intermediate.read_bytes())
        record, source_sha = read(upstream_output)
        seal, seal_sha = read(args.english_seal, args.english_seal_sha)
        out = augment_record(record, source_sha, args.english, seal, seal_sha, model)
        out = reselect(out, cuts, pin, "external-frozen-R17" if args.thresholds else "development-R3")
        out["upstream_scores_bytes"] = upstream_output.stat().st_size
        raw = (json.dumps(out, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()
        write_new_bytes(output, raw)


def rescore(args):
    model = model_hash()
    record, source_sha = read(args.scores, args.scores_sha)
    need(record.get("schema") == SCHEMA and record.get("model_manifest_sha256") == model,
         "anonymous scores belong to this R17 identity")
    need(record["n"] == len(record["rows"]) and all("r17" in r for r in record["rows"]),
         "complete R17 evidence rows")
    cuts, pin = thresholds(args.thresholds, args.thresholds_sha, model)
    out = reselect(record, cuts, pin, "external-frozen-R17")
    out["rescore_input_sha256"] = source_sha
    write(args.output, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify").set_defaults(run=lambda args: print(json.dumps(dict(model_manifest_sha256=model_hash(), inherited_assets=121, formal_gate_authority=False, training_authority=False))))
    a = commands.add_parser("augment")
    for name in ("scores", "english", "english-seal", "output"):
        a.add_argument("--"+name, type=Path, required=True)
    for name in ("scores-sha", "english-seal-sha"):
        a.add_argument("--"+name, required=True)
    a.add_argument("--thresholds", type=Path)
    a.add_argument("--thresholds-sha")
    a.set_defaults(run=augment)
    s = commands.add_parser("score")
    for name in ("manifest", "audio-dir", "emissions", "middle", "middle-seal", "english", "english-seal", "open-phones", "output", "upstream-output"):
        s.add_argument("--"+name, type=Path, required=True)
    for name in ("thresholds", "observer-seal", "native-lock"):
        s.add_argument("--"+name, type=Path)
    for name in ("manifest-sha", "observer-seal-sha", "middle-seal-sha", "open-phones-sha", "thresholds-sha"):
        s.add_argument("--"+name)
    s.add_argument("--english-seal-sha", required=True)
    s.add_argument("--emission-names", choices=("pcm", "id"), default="pcm")
    s.add_argument("--workers", type=int, default=1)
    s.set_defaults(run=score)
    r = commands.add_parser("rescore")
    for name in ("scores", "thresholds", "output"):
        r.add_argument("--"+name, type=Path, required=True)
    for name in ("scores-sha", "thresholds-sha"):
        r.add_argument("--"+name, required=True)
    r.set_defaults(run=rescore)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
