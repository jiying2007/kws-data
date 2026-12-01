"""Apply the frozen v3 phonetic scorer after all four native observations have sealed."""
import argparse
import hashlib
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import acoustic as s
# Import v2 by file name to keep this entry point usable when called as a library.
import importlib.util
entry = importlib.util.spec_from_file_location("frozen_alignment_reader", HERE.parent/"aligned-ipa-v2/evaluate.py")
previous = importlib.util.module_from_spec(entry)
entry.loader.exec_module(previous)
read, write, require = previous.read, previous.write, previous.require
sha, digest = s.file_hash, s.object_hash
ROLES = previous.ROLES


def verify_initialization(root):
    for provider, expected in s.P["native_initialization_sha256"].items():
        require(sha(root/"observations"/provider/"model-lock.json") == expected,
                "native initialization lock changed: "+provider)


def checked_batch(root, design_path, pin, role, registration, spent):
    verify_initialization(root)
    pcm, captures, hashes, labels = previous.verify_native(root,ROLES[role],registration["worker_sha256"])
    require(not spent.intersection(pcm.values()), "historical waveform reused")
    require(sha(design_path)==pin==registration["preregistered"][role]["design_sha256"], "preregistered design")
    design = read(design_path)
    engines, voices = previous.validated_design(design,role,registration)
    require(set(pcm)=={r["id"] for r in design["rows"]},"source/design universe")
    # Only opaque ID, native PCM, emissions and the common open lexicon reach the scorer.
    features = {}
    for ident,pcm_hash in pcm.items():
        raw = previous.native.regular(root/"observations/phoneme"/(ident+".f32"))
        require(hashlib.sha256(raw).hexdigest()==hashes[ident],"phoneme capture drift")
        with wave.open(str(root/"controls/blind"/(ident+".wav"))) as wav:
            payload=wav.readframes(wav.getnframes())
        require(hashlib.sha256(payload).hexdigest()==pcm_hash, "input PCM drift")
        audio = np.frombuffer(payload,dtype="<i2").astype(np.float64)/32768
        logits = np.frombuffer(raw,dtype="<f4").reshape(-1,len(labels))
        features[ident] = s.project(s.prepare(audio,logits,labels,design["open_phones"]))
    ordered = [features[r["id"]] for r in design["rows"]]
    return design, pcm, captures, ordered, engines, voices


def lock_for(data,reg):
    d,pcm,captures,features,engines,voices=data
    thresholds,counts=s.fit(d["rows"],features)
    return {"schema":"kws-acoustic-ipa-thresholds-v3","thresholds":thresholds,"counts":counts,
            **{k:reg[k] for k in ("scorer_sha256","protocol_sha256","worker_sha256","historical_pcm_sha256")},
            "calibration_design_sha256":reg["preregistered"]["scorer_calibration"]["design_sha256"],
            "batch_id":d["batch_id"],"engines":engines,"families":voices,"pcm":sorted(pcm.values()),
            "ids":sorted(pcm),"receipt_set_sha256":digest(captures)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("run","design","source-registration","history","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("design-sha256","source-registration-sha256"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--calibration-run",type=Path)
    parser.add_argument("--lock",type=Path)
    parser.add_argument("--lock-sha256")
    a=parser.parse_args(argv)
    require(all(version(name)==v for name,v in s.P["analysis_runtime"].items()),"scoring runtime changed")
    require(sha(a.source_registration)==a.source_registration_sha256,"registration digest")
    reg=read(a.source_registration)
    require(reg["protocol_sha256"]==sha(s.REGISTRY) and reg["scorer_sha256"]==s.scorer_hash()
            and reg["worker_sha256"]==digest(previous.frozen.expected_worker()),"frozen scorer or worker changed")
    require(sha(a.history)==reg["historical_pcm_sha256"]==s.P["historical_pcm_sha256"],"historical exclusion index")
    history=read(a.history)
    require(history==sorted(set(history)) and len(history)==reg["historical_pcm_count"]==s.P["historical_pcm_count"],
            "historical exclusion denominator")
    pins=reg["preregistered"]
    require(set(ROLES).issubset(pins) and len({pins[r]["design_sha256"] for r in ROLES})==2
            and all(pins[r]["planned"]==ROLES[r] and pins[r]["design_sha256"] not in s.P["excluded_designs"]
                    for r in ROLES), "new distinct prospective G1 designs required")
    roles=[r for r in ROLES if pins[r]["design_sha256"]==a.design_sha256]
    require(len(roles)==1,"unregistered study role")
    role=roles[0]
    lock=None
    if role=="scorer_blind":
        require(a.calibration_run and a.lock and a.lock_sha256,"blind requires positive original calibration")
        original=checked_batch(a.calibration_run,a.calibration_run/"design.json",
                               pins["scorer_calibration"]["design_sha256"],"scorer_calibration",reg,set(history))
        lock=lock_for(original,reg)
        require(lock["thresholds"] is not None and digest(lock)==a.lock_sha256==digest(read(a.lock)),
                "no positive anchored threshold lock")
    else:
        require(not any((a.calibration_run,a.lock,a.lock_sha256)),"calibration role only")
    data=checked_batch(a.run,a.design,a.design_sha256,role,reg,set(history))
    d,pcm,captures,features,engines,voices=data
    if role=="scorer_blind":
        require(set(engines)-set(lock["engines"]) and not set(voices).intersection(lock["families"])
                and not set(lock["ids"]).intersection(pcm) and not set(lock["pcm"]).intersection(pcm.values()),
                "held-out voice, engine or PCM overlaps calibration")
    a.output.mkdir(mode=0o700,exist_ok=False)
    write(a.output/"PRIVATE_ACOUSTICS.json",{r["id"]:previous.frozen.serializable(f)
           for r,f in zip(d["rows"],features,strict=True)})
    if role=="scorer_calibration":
        lock=lock_for(data,reg)
        passed=lock["thresholds"] is not None
        write(a.output/"CALIBRATION.json",{"schema":"kws-acoustic-ipa-calibration-v3","role":role,
              "batch_id":d["batch_id"],"planned_rows":len(pcm),"receipt_count":4*len(pcm),"passed":passed,
              "design_sha256":a.design_sha256,"source_registration_sha256":a.source_registration_sha256,
              **{k:lock[k] for k in ("protocol_sha256","scorer_sha256","worker_sha256","counts","receipt_set_sha256")}})
        if not passed:
            return 2
        write(a.output/"THRESHOLDS.json",lock)
    rows=[]
    for r,f in zip(d["rows"],features,strict=True):
        ident=r["id"]
        result,kind=s.decide(f,lock["thresholds"])
        rows.append({"id":ident,"condition_id":r["condition_id"],"acoustic_id":result,
                     "open_condition_id":kind,"pcm_sha256":pcm[ident],"receipt_sha256":captures[ident]})
    evidence={"schema":"kws-acoustic-ipa-evidence-v3","role":role,"batch_id":d["batch_id"],
              **{k:reg[k] for k in ("scorer_sha256","protocol_sha256","worker_sha256")},
              "thresholds_sha256":digest(lock),"rows":rows,"rows_sha256":digest(rows)}
    write(a.output/"FINAL_IPA_EVIDENCE.json",evidence)
    write(a.output/"PRIVATE_CONFUSION.json",previous.frozen.private_counts(d,rows))
    if role=="scorer_blind":
        gate=previous.frozen.gates(d,evidence,a.design_sha256)
        gate.update(schema="kws-acoustic-ipa-gate-v3",worker_sha256=reg["worker_sha256"],
                    source_registration_sha256=a.source_registration_sha256,
                    condition_denominators=dict(Counter(r["condition_id"] for r in rows)),
                    target_non_target_denominator=dict.fromkeys(s.ctc.TARGETS,132),
                    decisions=dict(Counter(r["acoustic_id"] for r in rows)),missing=0)
        write(a.output/"GATE.json",gate)
        return 0 if gate["passed"] else 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
