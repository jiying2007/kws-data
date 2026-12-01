"""Join observer recovery receipts against the original immutable VoxCPM source run."""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"automation"))
import english_voxcpm_v7_evaluate as evaluate
import english_voxcpm_v7_observe as observe
PLAN=ROOT/".github/triggers/voxcpm-v7-observer-recovery-plan.json"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--blind-source",type=Path,required=True)
    ap.add_argument("--observers",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    plan=json.loads(observe.regular(PLAN))
    identity=plan["source_run"]
    roots={p:(a.observers/p) if (a.observers/p).is_dir() else None for p in evaluate.PROVIDERS}
    result=evaluate.evaluate(a.source,a.blind_source,roots,a.output,identity,
                             seal_path=a.observers/"BLIND_SEAL.json")
    print(json.dumps({"status":result["status"],"observation_collection":result.get("observation_collection"),
      "machine_pronunciation_gate":result.get("machine_pronunciation_gate"),
      "naturalness_gate":result.get("naturalness_gate"),"scale_up_allowed":result.get("scale_up_allowed")},
      ensure_ascii=False,sort_keys=True))
if __name__=="__main__": main()
