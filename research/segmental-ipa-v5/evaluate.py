"""Evaluate the fifth G1 protocol from its original four native observations."""
import argparse
from collections import Counter
from importlib.metadata import version
import hashlib
import importlib.util
from pathlib import Path
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acoustic as scoring

spec = importlib.util.spec_from_file_location("native_alignment_reader", scoring.segment.ROOT/"aligned-ipa-v2/evaluate.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
read, write, require = native.read, native.write, native.require
sha, canonical = native.sha, native.digest
CAL, BLIND = "scorer_calibration", "scorer_blind"

def verified_inputs(args):
    require(sha(args.source_registration) == args.source_registration_sha256, "source registration changed")
    reg = read(args.source_registration)
    require(reg["schema"] == "kws-g1-source-registration-v4b" and reg.get("training_authority") is False, "requires independent B source registration")
    require(reg["scorer_sha256"] == scoring.scorer_hash() and reg["protocol_sha256"] == sha(scoring.REGISTRY), "scoring identity")
    require(reg["worker_sha256"] == canonical(native.frozen.expected_worker()), "native worker identity")
    require(sha(args.history_prefix) == reg["history_prefix_file_sha256"] == scoring.P["historical_pcm_sha256"], "frozen exposure prefix")
    prefix = read(args.history_prefix)
    require(prefix == sorted(set(prefix)) and len(prefix) == reg["history_prefix_count"] == scoring.P["historical_pcm_count"] == 6906, "prefix denominator")
    require(reg["development_challenge_design_sha256"] == scoring.P["development_challenge_design_sha256"], "independent development challenge identity")
    require(sha(args.development_challenge_manifest) == reg["development_challenge_manifest_sha256"], "anonymous challenge sources")
    challenge = read(args.development_challenge_manifest)["rows"]
    identifiers = sorted(row["id"] for row in challenge)
    added = {row["pcm_sha256"] for row in challenge}
    require(len(set(identifiers)) == len(identifiers) == len(added) == reg["development_challenge_pcm_count"] == 36, "36 independent challenge inputs")
    require(canonical(identifiers) == scoring.P["development_challenge_ids_sha256"], "challenge rows differ from reserved IDs")
    require(not set(prefix).intersection(added), "development challenge reuses earlier audio")
    require(sha(args.history) == reg["historical_pcm_sha256"], "complete exposure list digest")
    history = read(args.history)
    require(history == sorted(set(prefix).union(added)) and len(history) == reg["historical_pcm_count"] == 6942, "complete exposure set")
    pins = reg["preregistered"]
    require(set(pins) == {CAL, BLIND} and all(pins[k]["planned"] == n for k,n in native.ROLES.items()), "two prospective cohorts")
    require(pins[CAL]["design_sha256"] != pins[BLIND]["design_sha256"]
            and all(pin["design_sha256"] not in scoring.P["excluded_designs"] for pin in pins.values()), "new distinct cohort designs required")
    roles = [k for k,v in pins.items() if v["design_sha256"] == args.design_sha256]
    require(len(roles) == 1, "unregistered design")
    return reg, set(history), roles[0]

def read_batch(root, design_file, role, reg, history):
    for provider,pin in scoring.P["native_initialization_sha256"].items():
        require(sha(root/"observations"/provider/"model-lock.json") == pin, "model initialization changed")
    require(set(scoring.P["native_initialization_sha256"]) == {"phoneme","qwen","parakeet","whisper"}, "four model identities required")
    pcms,captures,logit_hashes,labels = native.verify_native(root,native.ROLES[role],reg["worker_sha256"])
    require(not history.intersection(pcms.values()), "previously exposed PCM")
    require(sha(design_file) == reg["preregistered"][role]["design_sha256"], "design changed")
    design = read(design_file)
    engines,families = native.validated_design(design,role,reg)
    require({row["id"] for row in design["rows"]} == set(pcms), "source universe")
    measured = {}
    for ident,pcm_hash in pcms.items():
        raw = native.native.regular(root/"observations/phoneme"/(ident+".f32"))
        require(hashlib.sha256(raw).hexdigest() == logit_hashes[ident], "native frames changed")
        logits = np.frombuffer(raw,dtype="<f4").reshape(-1,len(labels))
        with wave.open(str(root/"controls/blind"/(ident+".wav"))) as stream:
            payload = stream.readframes(stream.getnframes())
        require(hashlib.sha256(payload).hexdigest() == pcm_hash, "native waveform changed")
        audio = np.frombuffer(payload,"<i2").astype(np.float64)/32768
        measured[ident] = scoring.project(scoring.prepare(audio,logits,labels,design["open_phones"]))
    return design,pcms,captures,measured,engines,families

def calibration_lock(batch,reg):
    design,pcms,captures,measured,engines,families = batch
    rows = design["rows"]
    settings,counts = scoring.fit(rows,[measured[r["id"]] for r in rows])
    return {"schema":"kws-segmental-ipa-thresholds-v5","thresholds":settings,"counts":counts,
            **{k:reg[k] for k in ("scorer_sha256","protocol_sha256","worker_sha256","historical_pcm_sha256")},
            "calibration_design_sha256":reg["preregistered"][CAL]["design_sha256"],
            "batch_id":design["batch_id"],"engines":engines,"families":families,"ids":sorted(pcms),
            "pcm":sorted(pcms.values()),"receipt_set_sha256":canonical(captures)}

def run(args):
    reg,history,role = verified_inputs(args)
    for name,expected in scoring.P.get("analysis_runtime",{}).items():
        require(version(name) == expected,"registered analysis runtime changed")
    lock = None
    if role == BLIND:
        require(args.calibration_run and args.lock and args.lock_sha256,"missing original calibration and lock")
        original = read_batch(args.calibration_run,args.calibration_run/"design.json",CAL,reg,history)
        lock = calibration_lock(original,reg)
        require(lock["thresholds"] is not None and canonical(lock) == args.lock_sha256 == canonical(read(args.lock)), "inexact or failed calibration")
    else:
        require(not any((args.lock,args.lock_sha256,args.calibration_run)), "calibration must fit original grid")
    batch = read_batch(args.run,args.design,role,reg,history)
    design,pcms,captures,measured,engines,families = batch
    if role == BLIND:
        require(set(engines)-set(lock["engines"]) and not set(families).intersection(lock["families"])
                and not set(pcms).intersection(lock["ids"]) and not set(pcms.values()).intersection(lock["pcm"]), "cross-cohort reuse")
    args.output.mkdir(mode=0o700,exist_ok=False)
    write(args.output/"PRIVATE_ACOUSTICS.json",native.frozen.serializable(measured))
    common = {"role":role,"batch_id":design["batch_id"],
              **{k:reg[k] for k in ("protocol_sha256","scorer_sha256","worker_sha256")}}
    if role == CAL:
        lock=calibration_lock(batch,reg)
        passed=lock["thresholds"] is not None
        write(args.output/"CALIBRATION.json",{**common,"schema":"kws-segmental-ipa-calibration-v5",
              "planned_rows":len(pcms),"receipt_count":4*len(pcms),"passed":passed,"counts":lock["counts"],
              "source_registration_sha256":args.source_registration_sha256,"design_sha256":args.design_sha256,"receipt_set_sha256":lock["receipt_set_sha256"]})
        if not passed:
            return 2
        write(args.output/"THRESHOLDS.json",lock)
    rows=[]
    for r in design["rows"]:
        ident=r["id"];pred,open_id=scoring.decide(measured[ident],lock["thresholds"])
        rows.append({"id":ident,"condition_id":r["condition_id"],"acoustic_id":pred,"open_condition_id":open_id,
                     "pcm_sha256":pcms[ident],"receipt_sha256":captures[ident]})
    evidence={**common,"schema":"kws-segmental-ipa-evidence-v5","thresholds_sha256":canonical(lock),"rows":rows,"rows_sha256":canonical(rows)}
    write(args.output/"FINAL_IPA_EVIDENCE.json",evidence)
    write(args.output/"PRIVATE_CONFUSION.json",native.frozen.private_counts(design,rows))
    if role == BLIND:
        gate=native.frozen.gates(design,evidence,args.design_sha256)
        gate.update(schema="kws-segmental-ipa-gate-v5",worker_sha256=reg["worker_sha256"],
                    source_registration_sha256=args.source_registration_sha256,condition_denominators=dict(Counter(r["condition_id"] for r in rows)),
                    target_non_target_denominator=dict.fromkeys(native.s.TARGETS,132),decisions=dict(Counter(r["acoustic_id"] for r in rows)),missing=0)
        write(args.output/"GATE.json",gate)
        return 0 if gate["passed"] else 2
    return 0

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","design","source-registration","history","history-prefix","development-challenge-manifest","output"):
        p.add_argument("--"+name,type=Path,required=True)
    for name in ("design-sha256","source-registration-sha256"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--calibration-run",type=Path)
    p.add_argument("--lock",type=Path)
    p.add_argument("--lock-sha256")
    return run(p.parse_args(argv))
if __name__=="__main__":
    raise SystemExit(main())
