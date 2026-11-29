"""One-shot recovery of four blind observers over an already-generated VoxCPM source packet.

The prior observer jobs made zero forward calls because Python -S hid venv packages.
This runner deliberately uses the active venv site-packages and never invokes TTS.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, signal
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
AUTOMATION=ROOT/"automation"
sys.path.insert(0,str(AUTOMATION))
import english_voxcpm_v7_generate as generate
import english_voxcpm_v7_observe as observe
RECOVERY_PLAN=ROOT/".github/triggers/voxcpm-v7-observer-recovery-plan.json"
PILOT_PLAN=ROOT/".github/triggers/voxcpm-v7-pilot-plan.json"

def need(value,reason):
    if not value: raise ValueError(reason)

def current_identity():
    return {"repository":os.environ.get("GITHUB_REPOSITORY"),"commit":os.environ.get("GITHUB_SHA"),
      "run_id":os.environ.get("GITHUB_RUN_ID"),"run_attempt":os.environ.get("GITHUB_RUN_ATTEMPT"),
      "event":os.environ.get("GITHUB_EVENT_NAME")}

def verify_recovery_context(plan):
    actual=current_identity()
    need(plan.get("enabled") is True and plan.get("repository")=="jiying2007/kws-data","RECOVERY_ENABLED_REPOSITORY")
    need(actual["repository"]==plan["repository"] and actual["event"]=="push" and actual["run_attempt"]=="1"
      and os.environ.get("GITHUB_REF")=="refs/heads/main","FIRST_PUBLIC_RECOVERY_PUSH")
    need(re.fullmatch(r"[0-9a-f]{40}",actual["commit"] or "") and re.fullmatch(r"[1-9][0-9]*",actual["run_id"] or ""),"CURRENT_PUSH_IDENTITY")
    event=observe.read(os.environ["GITHUB_EVENT_PATH"])
    need(event.get("before")==plan["main_before"] and event.get("after")==actual["commit"]
      and event.get("repository",{}).get("private") is False
      and event.get("repository",{}).get("full_name")==actual["repository"],"EXACT_PUBLIC_RECOVERY_SUCCESSOR")
    return actual

def source_identity(plan):
    identity=plan["source_run"]
    need(identity=={"repository":"jiying2007/kws-data","commit":"665db462623ef877dd62e98ae2f96734d4fb6c08",
      "run_id":"46224271719","run_attempt":"1","event":"push"},"FROZEN_ORIGINAL_SOURCE_RUN")
    return identity

def run(provider,blind_root,output_root,asset_root):
    recovery=json.loads(observe.regular(RECOVERY_PLAN))
    verify_recovery_context(recovery)
    pilot=json.loads(observe.regular(PILOT_PLAN))
    observe.source_check(pilot)
    need(provider in observe.PROVIDERS and provider in recovery["providers"],"FIXED_RECOVERY_PROVIDER")
    need(recovery["retry_count"]==0 and recovery["maximum_calls_per_observer"]==12
      and recovery["maximum_total_model_calls"]==48 and recovery["training_allowed"] is False
      and recovery["calibration_locked_bytes_opened"] is False and recovery["automatic_expansion"] is False,
      "RECOVERY_BUDGET_AND_RESEARCH_ONLY")
    identity=source_identity(recovery)
    source_root=Path(blind_root).absolute()
    source,rows=generate.validate_blind_source(source_root,identity)
    need(len(rows)==recovery["rows"]==12,"EXACT_REUSED_TWELVE_SOURCE_ROWS")
    source_sha=observe.sha(observe.regular(source_root/"BLIND_SOURCE.json"))
    output=Path(output_root).absolute(); assets=Path(asset_root).absolute()
    for path in (output,assets):
        need(not path.exists() and path.parent.is_dir() and not any(p.is_symlink() for p in (path,*path.parents)),
          "FRESH_PRIVATE_RECOVERY_DIRECTORY")
    need(output!=source_root and output not in source_root.parents and source_root not in output.parents
      and assets!=source_root and assets not in source_root.parents and source_root not in assets.parents
      and assets!=output and assets not in output.parents and output not in assets.parents,
      "RECOVERY_SOURCE_OUTPUT_ASSET_SEPARATION")
    output.mkdir(mode=0o700)
    ledger=observe.initial_rows(rows)
    observe.write(output/"STARTED.json",{"schema":observe.SCHEMA,"provider":provider,"run":identity,
      "source_sha256":source_sha,"denominator":12,"maximum_calls":12,**observe.FLAGS})
    failure=None
    previous=signal.signal(signal.SIGALRM,lambda signum,frame: (_ for _ in ()).throw(TimeoutError("OBSERVER_DEADLINE")))
    try:
        observe.write(output/"MODEL_LOAD_STARTED.json",{"provider":provider,"actual_forward_attempts":0})
        signal.alarm(840)
        loaded=observe._load(provider,assets,output)
        signal.alarm(0)
        backend,lock=(loaded[:3],loaded[3]) if provider=="phoneme" else loaded
        observe.write(output/"MODEL_LOCK.json",lock)
        signal.alarm(2040)
        observe._execute_rows(provider,source_root,rows,output,identity,source_sha,backend,ledger)
        signal.alarm(0)
    except BaseException as exc:
        failure=type(exc).__name__+": "+str(exc)[:2000]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        if assets.exists(): shutil.rmtree(assets)
    result=observe._finish(output,provider,ledger,identity,source_sha,failure)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-check",action="store_true")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--provider",choices=observe.PROVIDERS)
    ap.add_argument("--blind-source",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--assets",type=Path)
    a=ap.parse_args()
    if a.source_check:
        recovery=json.loads(observe.regular(RECOVERY_PLAN)); observe.source_check(json.loads(observe.regular(PILOT_PLAN)))
        need(recovery["source_artifacts"]["blind"]["id"]==15294824534 and recovery["source_artifacts"]["full"]["id"]==15295008777,
          "FROZEN_SOURCE_ARTIFACT_IDS")
        print(json.dumps({"status":"SOURCE_ONLY","providers":observe.PROVIDERS,"model_calls":0,"tts_calls":0},sort_keys=True)); return
    need(a.run and a.provider and a.blind_source and a.output and a.assets,"RECOVERY_RUN_ARGUMENTS")
    result=run(a.provider,a.blind_source,a.output,a.assets)
    print(json.dumps({"provider":a.provider,"status":result["status"],"actual_forward_attempts":result["actual_forward_attempts"],
      "native_forward_returns":result["native_forward_returns"],"completed_count":result["completed_count"]},sort_keys=True))
if __name__=="__main__": main()
