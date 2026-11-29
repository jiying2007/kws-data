"""Independent readback join for the VoxCPM 12-clip / four-observer pilot."""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import english_voxcpm_v7_generate as generate
import english_voxcpm_v7_observe as observe

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/".github/triggers/voxcpm-v7-pilot-plan.json"
PROVIDERS=("qwen","whisper","parakeet","phoneme")

def need(v,c):
    if not v: raise ValueError(c)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def canonical(v): return (json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
def read(p):
    p=Path(p); need(p.is_file() and not p.is_symlink(),"REGULAR_EVALUATION_INPUT")
    return json.loads(p.read_bytes())
def normalize_text(s):
    return re.sub(r"[^a-z0-9]+"," ",s.lower()).strip()
def normalize_ipa(tokens):
    value="".join(tokens) if isinstance(tokens,list) else str(tokens or "")
    return value.replace("/","").replace("ˈ","").replace("ˌ","").replace(".","").replace(" ","").replace("ɹ","r")
def expected_ipa(candidate):
    return "heɪmɛroʊ" if candidate=="MERO" else "heɪvoʊsən"

def evaluate(source_root, blind_source_root, observer_roots, output, identity):
    plan=read(PLAN)
    observe.source_check(plan)
    report={"schema":"english-voxcpm-v7-pilot-evaluation-v1","run":identity,
      "diagnostic_only":True,"training_allowed":False,"product_promotion_allowed":False,
      "calibration_locked_bytes_opened":False,"retry_count":0,"providers":list(PROVIDERS),
      "source_status":"UNKNOWN","observer_summaries":{},"rows":[]}
    try:
        source, successful=generate.validate_source(source_root,identity)
        report["source_status"]="PASS"
        report["source"]={"schema":source["schema"],"plan_sha256":source["plan_sha256"],
          "donor_artifact":source["donor_artifact"],"tts":source["tts"],
          "historical_duplicate_check":source["historical_duplicate_check"],
          "historical_audio_members_opened":False,"successful_rows":len(successful)}
    except Exception as exc:
        report.update(status="INCOMPLETE_SOURCE",error=type(exc).__name__+": "+str(exc)[:1500],
          scale_up_allowed=False,naturalness_gate="NOT_RUN")
        return write_report(output,report)

    try:
        blind_source, blind_rows = generate.validate_blind_source(blind_source_root,identity)
        report["blind_source_status"]="PASS"
    except Exception as exc:
        report.update(status="INCOMPLETE_BLIND_SOURCE",blind_source_status="FAIL",
          error=type(exc).__name__+": "+str(exc)[:1500],scale_up_allowed=False,naturalness_gate="NOT_RUN")
        return write_report(output,report)

    observations={}
    for provider in PROVIDERS:
        root=observer_roots.get(provider)
        try:
            result=observe.readback(provider=provider,source_root=blind_source_root,
                observer_root=root,plan=plan,run_identity=identity)
            report["observer_summaries"][provider]=result["summary"]
            observations[provider]={r["id"]:r for r in result["rows"]}
        except Exception as exc:
            report["observer_summaries"][provider]={"provider":provider,"status":"READBACK_FAILED",
                "error":type(exc).__name__+": "+str(exc)[:1200],"denominator":12,
                "unknown_count":12,"actual_forward_attempts":None}
            observations[provider]={}

    for row in source["rows"]:
        item={"id":row["id"],"candidate":row["candidate"],"requested_text":row["requested_text"],
          "ipa":row["ipa"],"speed":row["speed"],"tempo_factor":row["tempo_factor"],
          "source_role":row["source_role"],"source_group_id":row["source_group_id"],
          "wav_sha256":row.get("wav_sha256"),"pcm_sha256":row.get("pcm_sha256"),
          "generation_status":row["generation_status"],"observers":{}}
        for provider in PROVIDERS:
            observed=observations[provider].get(row["id"])
            if observed is None:
                item["observers"][provider]={"status":"unknown","value":None}
                continue
            if provider=="phoneme":
                tokens=observed.get("phone_tokens")
                norm=normalize_ipa(tokens)
                target=expected_ipa(row["candidate"])
                item["observers"][provider]={"status":observed.get("status"),
                    "phone_tokens":tokens,"normalized_ipa":norm,
                    "exact_ipa_support":bool(norm and norm==target),
                    "capture_sha256":observed.get("capture_sha256")}
            else:
                transcript=observed.get("raw_transcript")
                exact=normalize_text(transcript or "")==normalize_text(row["requested_text"])
                item["observers"][provider]={"status":observed.get("status"),
                    "raw_transcript":transcript,"normalized_transcript":normalize_text(transcript or ""),
                    "exact_text_match":exact,"capture_sha256":observed.get("capture_sha256")}
        item["four_observers_complete"]=all(item["observers"][p].get("status")=="success" for p in PROVIDERS)
        item["three_asr_exact_agreement"]=all(item["observers"][p].get("exact_text_match") is True
                                                for p in ("qwen","whisper","parakeet"))
        item["independent_phoneme_support"]=item["observers"]["phoneme"].get("exact_ipa_support") is True
        report["rows"].append(item)

    per_candidate={}
    for candidate in ("MERO","VOSEN"):
        rows=[r for r in report["rows"] if r["candidate"]==candidate]
        per_candidate[candidate]={
          "denominator":len(rows),
          "all_four_observers_complete":sum(r["four_observers_complete"] for r in rows),
          "three_asr_exact_agreement":sum(r["three_asr_exact_agreement"] for r in rows),
          "independent_phoneme_support":sum(r["independent_phoneme_support"] for r in rows),
          "source_audio_quality_pass":sum(r["generation_status"]=="success" for r in rows),
        }
    all_complete=all(x["all_four_observers_complete"]==6 for x in per_candidate.values())
    all_asr=all(x["three_asr_exact_agreement"]==6 for x in per_candidate.values())
    all_phone=all(x["independent_phoneme_support"]==6 for x in per_candidate.values())
    report["candidate_summary"]=per_candidate
    report["observation_collection"]="COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"
    report["machine_pronunciation_gate"]="PASS" if all_asr and all_phone else "NOT_PASSED"
    report["naturalness_gate"]="REQUIRES_BLIND_HUMAN_LISTENING"
    report["commercial_derivative_clearance"]="NOT_ASSERTED_LEGAL_REVIEW_REQUIRED"
    report["scale_up_allowed"]=False
    report["scale_up_blockers"]=[]
    if not all_complete: report["scale_up_blockers"].append("FOUR_OBSERVER_COMPLETENESS")
    if not all_asr: report["scale_up_blockers"].append("THREE_ASR_EXACT_AGREEMENT")
    if not all_phone: report["scale_up_blockers"].append("INDEPENDENT_PHONEME_SUPPORT")
    report["scale_up_blockers"].append("BLIND_HUMAN_NATURALNESS_REVIEW")
    report["scale_up_blockers"].append("COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW")
    report["status"]="FOUR_OBSERVER_COLLECTION_COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"
    return write_report(output,report)

def write_report(output,report):
    output=Path(output); need(not output.exists(),"FRESH_EVALUATION_OUTPUT")
    output.mkdir(parents=True)
    raw=canonical(report)
    with (output/"PILOT_EVALUATION.json").open("xb") as f:f.write(raw)
    files=[{"path":"PILOT_EVALUATION.json","bytes":len(raw),"sha256":sha(raw)}]
    with (output/"FILES.json").open("xb") as f:f.write(canonical({"schema":"english-voxcpm-v7-evaluation-files-v1",
      "files":files,"self_excluded":"FILES.json"}))
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--blind-source",type=Path,required=True)
    ap.add_argument("--observers",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    identity={"repository":os.environ["GITHUB_REPOSITORY"],"commit":os.environ["GITHUB_SHA"],
      "run_id":os.environ["GITHUB_RUN_ID"],"run_attempt":os.environ["GITHUB_RUN_ATTEMPT"],
      "event":os.environ["GITHUB_EVENT_NAME"]}
    roots={p:(a.observers/p) if (a.observers/p).is_dir() else None for p in PROVIDERS}
    result=evaluate(a.source,a.blind_source,roots,a.output,identity)
    print(json.dumps({"status":result["status"],"observation_collection":result.get("observation_collection"),
      "machine_pronunciation_gate":result.get("machine_pronunciation_gate"),
      "scale_up_allowed":result.get("scale_up_allowed")},ensure_ascii=False,sort_keys=True))
if __name__=="__main__": main()
