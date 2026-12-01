"""Calibrate or evaluate a new G1 batch after verifying all four independent seals."""
import argparse
from collections import Counter
import hashlib
import itertools
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scoring as s
import final_ipa_evaluate as frozen
import english_voxcpm_v7_observe as native

read, write = frozen.read, frozen.write
require, sha, digest = s.require, s.file_hash, s.object_hash
OLD_CAL = "8be06946eb602f546b25168a9b01d778260265289327bcf26e444b46bc894cc4"
OLD_BLIND = "499ea9f6d7068f3fdcf7d3b46fe3b8306044439a1007bc6fe5f36cad96dcbfee"
ROLES = {"scorer_calibration": 72, "scorer_blind": 144}


def verify_native(root, expected_count, worker_sha):
    """Validate waveform identity and every native attempt/return/capture before reading labels."""
    registered_worker = frozen.expected_worker()
    require(digest(registered_worker) == worker_sha, "registered worker pin")
    blind = root / "controls/blind"
    manifest = blind / "manifest.json"
    rows = read(manifest)["rows"]
    ids = [r["id"] for r in rows]
    require(len(rows) == len(set(ids)) == len({r["pcm_sha256"] for r in rows}) == expected_count
            and all(re.fullmatch("[a-f0-9]{32}", i) for i in ids), "anonymous source denominator")
    require({p.name for p in blind.iterdir()} == {"manifest.json", *(i + ".wav" for i in ids)},
            "observer mount exposes extra files")
    for row in rows:
        path = blind / (row["id"] + ".wav")
        require(set(row) == {"id","pcm_sha256","samples","wav_sha256"} and sha(path) == row["wav_sha256"],
                "WAV provenance")
        with wave.open(str(path)) as wav:
            require((wav.getframerate(), wav.getsampwidth(), wav.getnchannels(), wav.getnframes())
                    == (16000, 2, 1, row["samples"]), "PCM geometry")
            payload = wav.readframes(wav.getnframes())
        require(len(payload) == 2*row["samples"] and hashlib.sha256(payload).hexdigest() == row["pcm_sha256"],
                "PCM identity")
    captures = {i:{} for i in ids}
    logits_sha = {}
    tokens, labels = s.vocabulary(root / "weights/phoneme/vocab.json")
    for provider in s.P["observers"]:
        home = root / "observations" / provider
        pre = read(home / "preflight.json")
        require(pre["provider"] == provider and pre["rows"] == len(rows) and pre["manifest"] == sha(manifest)
                and pre["network_connect_denied"] is True and pre["training"] is False
                and pre["identity"] == native.identity(provider) and pre["worker_files"] == registered_worker
                and pre["runtime_lock"] == sha(s.AUTOMATION / "runtime-locks" / f"voxcpm-{provider}.txt")
                and bool(read(home / "model-lock.json")), "observer preflight/worker identity")
        records = read(home / "sealed.json")["rows"]
        require([r["id"] for r in records] == ids, "sealed order")
        for row, record in zip(rows, records, strict=True):
            i, pcm = row["id"], row["pcm_sha256"]
            capture = home / (i + ".capture.json")
            raw = read(capture)
            captures[i][provider] = sha(capture)
            require(record == {"id":i,"input":pcm,"capture":captures[i][provider]} and raw["input"] == pcm
                    and read(home/(i+".started.json")) == {"input":pcm,"attempts":1}
                    and read(home/(i+".returned.json")) == {"input":pcm,"native_return":True}, "native receipts")
            if provider == "phoneme":
                packet = native.regular(home/(i+".f32"))
                logits_sha[i] = hashlib.sha256(packet).hexdigest()
                require(logits_sha[i] == raw["logits_sha256"], "native logits")
                mat = np.frombuffer(packet,dtype="<f4").reshape(-1,len(tokens))
                require(len(mat) == (row["samples"]-400)//320+1 and np.isfinite(mat).all(), "native frame geometry")
                argmax = mat.argmax(axis=1).tolist()
                decoded = [tokens[x] for x,_ in itertools.groupby(argmax) if x not in s.P["silent_ids"]]
                require(argmax == raw["frame_ids"] and decoded == raw["tokens"], "native independent readback")
            else:
                require(isinstance(raw["transcript"],str), "missing native text return")
    return {r["id"]:r["pcm_sha256"] for r in rows}, captures, logits_sha, labels


def validated_design(design, role, registration):
    d = design
    require(d["schema"] == "kws-final-ipa-design-v1" and d["role"] == role and
            d["batch_id"] == registration["preregistered"][role]["batch_id"]
            and all(d[k] == registration[k] for k in ("scorer_sha256","protocol_sha256","worker_sha256")),
            "registered role, scorer and cohort identity")
    rows = d["rows"]
    voices = sorted({r["voice_family"] for r in rows})
    engines = sorted({r["engine"] for r in rows})
    per = 3 if role == "scorer_calibration" else 6
    cells = Counter((r["engine"],r["voice_family"],r["condition_id"]) for r in rows)
    require(len(rows) == ROLES[role] and len({r["id"] for r in rows}) == len(rows)
            and len(engines) == 2 and len(voices) == 2*per
            and all(len({r["voice_family"] for r in rows if r["engine"] == e}) == per for e in engines)
            and all(cells[e,v,c] == 1 for e,v,_ in cells for c in (*s.NAMED,*s.OPEN)), "factorial provenance")
    partial = [r for r in rows if r["condition_id"] == "PARTIAL"]
    require(Counter(r["partial_family"] for r in partial) == dict.fromkeys(s.TARGETS,per)
            and all(r["truncation"] for r in partial), "partial control balance")
    require(set(d["open_phones"]) == set(s.OPEN) and d["open_phones"]["HEY"] == ["heɪ"],
            "registered open controls")
    return engines, voices


def development_exclusions(manifest):
    require(sha(manifest) == s.P["development_exclusions"]["spent72_manifest"], "spent development pin")
    stop = read(manifest)["rows"]
    prior = read(s.HERE.parent/"synthetic-controls-v7/public/rows.json")["rows"]
    require(len(stop) == 72 and len(prior) == 24, "registered development denominators")
    return {r["pcm_sha256"] for r in [*prior,*stop]}


def checked_batch(root, design_path, pin, role, reg, spent):
    pcm, captures, hashes, labels = verify_native(root, ROLES[role], reg["worker_sha256"])
    require(not spent.intersection(pcm.values()), "spent development PCM reused")
    require(sha(design_path) == pin == reg["preregistered"][role]["design_sha256"], "preregistered design")
    d = read(design_path)
    engines, voices = validated_design(d, role, reg)
    require(set(pcm) == {r["id"] for r in d["rows"]}, "design PCM universe")
    features = []
    for row in d["rows"]:
        i = row["id"]
        packet = native.regular(root/"observations/phoneme"/(i+".f32"))
        require(hashlib.sha256(packet).hexdigest() == hashes[i], "sealed logits drift")
        features.append(s.features(np.frombuffer(packet,dtype="<f4").reshape(-1,len(labels)),labels,d["open_phones"]))
    return d, pcm, captures, features, engines, voices


def lock_for(cal, reg):
    d, pcm, captures, features, engines, voices = cal
    settings, counts = s.fit(d,features)
    lock = {"schema":"kws-aligned-ipa-thresholds-v2", "thresholds":settings, "counts":counts,
            **{k:reg[k] for k in ("scorer_sha256","protocol_sha256","worker_sha256")},
            "calibration_design_sha256":reg["preregistered"]["scorer_calibration"]["design_sha256"],
            "batch_id":d["batch_id"], "engines":engines, "families":voices, "pcm":sorted(pcm.values()),
            "ids":sorted(pcm), "receipt_set_sha256":digest(captures)}
    return lock


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run","design","source-registration","development-manifest","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("design-sha256","source-registration-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--calibration-run",type=Path)
    p.add_argument("--lock",type=Path)
    p.add_argument("--lock-sha256")
    a = p.parse_args(argv)
    require(sha(a.source_registration) == a.source_registration_sha256, "registration digest")
    require(all(version(k) == v for k,v in s.P["analysis_runtime"].items()), "scoring runtime pin")
    spent = development_exclusions(a.development_manifest)
    reg = read(a.source_registration)
    require(reg["protocol_sha256"] == sha(s.REGISTRY) and reg["scorer_sha256"] == s.scorer_hash()
            and reg["worker_sha256"] == digest(frozen.expected_worker()), "scorer/worker registration")
    pins = reg["preregistered"]
    require(set(ROLES).issubset(pins) and len({pins[k]["design_sha256"] for k in ROLES}) == 2
            and all(pins[k]["design_sha256"] not in (OLD_CAL,OLD_BLIND) for k in ROLES),
            "new calibration and unopened blind designs required")
    roles = [k for k in ROLES if pins[k]["design_sha256"] == a.design_sha256]
    require(len(roles) == 1, "unregistered G1 cohort")
    role = roles[0]
    lock = None
    if role == "scorer_blind":
        require(a.calibration_run and a.lock and a.lock_sha256, "blind requires frozen calibration")
        restored = checked_batch(a.calibration_run,a.calibration_run/"design.json",
                                 pins["scorer_calibration"]["design_sha256"],"scorer_calibration",reg,spent)
        lock = lock_for(restored,reg)
        require(lock["thresholds"] is not None and digest(lock) == a.lock_sha256
                and digest(read(a.lock)) == a.lock_sha256, "no positive restored threshold lock")
    else:
        require(not a.calibration_run and not a.lock and not a.lock_sha256, "calibration role only")
    data = checked_batch(a.run,a.design,a.design_sha256,role,reg,spent)
    d,pcm,captures,features,engines,voices = data
    if role == "scorer_blind":
        require(set(engines)-set(lock["engines"]) and not set(voices).intersection(lock["families"])
                and not set(lock["ids"]).intersection(pcm) and not set(lock["pcm"]).intersection(pcm.values()),
                "role, engine, family or PCM overlap")
    a.output.mkdir(mode=0o700,exist_ok=False)
    write(a.output/"PRIVATE_ACOUSTICS.json",{r["id"]:frozen.serializable(f) for r,f in zip(d["rows"],features,strict=True)})
    if role == "scorer_calibration":
        lock = lock_for(data,reg)
        ok = lock["thresholds"] is not None
        write(a.output/"CALIBRATION.json",{"schema":"kws-aligned-ipa-calibration-v2","role":role,
              "batch_id":d["batch_id"],"planned_rows":len(pcm),"receipt_count":4*len(pcm),"passed":ok,
              "design_sha256":a.design_sha256,"source_registration_sha256":a.source_registration_sha256,
              **{k:lock[k] for k in ("protocol_sha256","scorer_sha256","worker_sha256","counts","receipt_set_sha256")}})
        if not ok:
            return 2
        write(a.output/"THRESHOLDS.json",lock)
    rows = []
    for r,f in zip(d["rows"],features,strict=True):
        i = r["id"]
        observed,kind = s.decide(f,lock["thresholds"])
        rows.append({"id":i,"condition_id":r["condition_id"],"acoustic_id":observed,
                     "open_condition_id":kind,"pcm_sha256":pcm[i],"receipt_sha256":captures[i]})
    evidence = {"schema":"kws-aligned-ipa-evidence-v2","role":role,"batch_id":d["batch_id"],
                **{k:reg[k] for k in ("scorer_sha256","protocol_sha256","worker_sha256")},
                "thresholds_sha256":digest(lock),"rows":rows,"rows_sha256":digest(rows)}
    write(a.output/"FINAL_IPA_EVIDENCE.json",evidence)
    write(a.output/"PRIVATE_CONFUSION.json",frozen.private_counts(d,rows))
    if role == "scorer_blind":
        gate = frozen.gates(d,evidence,a.design_sha256)
        gate.update(schema="kws-aligned-ipa-gate-v2",worker_sha256=reg["worker_sha256"],
                    source_registration_sha256=a.source_registration_sha256,
                    condition_denominators=dict(Counter(r["condition_id"] for r in rows)),
                    target_non_target_denominator=dict.fromkeys(s.TARGETS,132),
                    decisions=dict(Counter(r["acoustic_id"] for r in rows)),missing=0)
        write(a.output/"GATE.json",gate)
        return 0 if gate["passed"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
