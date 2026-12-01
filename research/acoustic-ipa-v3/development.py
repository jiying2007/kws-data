"""Diagnostic nested cross-validation using the two previously spent calibration cohorts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0,str(Path(__file__).resolve().parent))
import acoustic
import fit_onset
import fit_vowel
import onset
import vowel
import evaluate


def load(roots):
    rows, records, first, second, previous = [], [], [], [], []
    for root,design_pin in zip(roots,fit_onset.DESIGNS,strict=True):
        manifest=root/"design.json"
        acoustic.require(acoustic.file_hash(manifest)==design_pin,"only spent calibration cohorts")
        evaluate.verify_initialization(root)
        pcm,_,hashes,labels=evaluate.previous.verify_native(root,72,acoustic.object_hash(evaluate.previous.frozen.expected_worker()))
        design=evaluate.read(manifest)
        for r in design["rows"]:
            ident=r["id"]
            with wave.open(str(root/"controls/blind"/(ident+".wav"))) as wav:
                raw=wav.readframes(wav.getnframes())
            packet=(root/"observations/phoneme"/(ident+".f32")).read_bytes()
            acoustic.require(evaluate.hashlib.sha256(raw).hexdigest()==pcm[ident] and
                             evaluate.hashlib.sha256(packet).hexdigest()==hashes[ident],"sealed inputs")
            x=np.frombuffer(raw,dtype="<i2").astype(np.float64)/32768
            lg=np.frombuffer(packet,dtype="<f4").reshape(-1,len(labels)).astype(np.float64)
            lp=lg-logsumexp(lg,axis=1,keepdims=True)
            rows.append(dict(r,batch=design["batch_id"]))
            records.append(acoustic.prepare(x,lg,labels,design["open_phones"]))
            previous.append(acoustic.ctc.features(lg,labels,design["open_phones"]))
            for dest,module in ((first,onset),(second,vowel)):
                values=module.acoustic_features(x,lp,labels)
                dest.append(values)
    return rows, records, first, second, previous


def calibrate_cues(train, rows, features, records):
    scores=[]
    for members,positives,fit,values in (
            (acoustic.SECOND,("VOSEN","VOZEN"),fit_onset.fit,features[0]),
            (acoustic.FIRST,("MIRO",),fit_vowel.fit,features[1])):
        index=[i for i in train if rows[i]["condition_id"] in members and values[i] is not None]
        labels=np.asarray([int(rows[i]["condition_id"] in positives) for i in index])
        mean,std,w=fit(np.stack([values[i] for i in index]),labels)
        scores.append([float(((x-mean)/std)@w) if x is not None else 0. for x in values])
    return [acoustic.project(dict(r,v_score=v,i_score=i)) for r,v,i in zip(records,*scores,strict=True)]


def fit_v2(rows,features):
    # Same zero-error, strict worst-engine maximization and grid order as the two-engine v2 calibrator.
    best=0
    result=None
    engines={r["engine"] for r in rows}
    for t in acoustic.ctc.grid():
        correct=Counter()
        for r,f in zip(rows,features,strict=True):
            pred=acoustic.ctc.decide(f,t)[0]
            if pred in acoustic.NAMED:
                if pred!=r["condition_id"]:
                    break
                correct[r["engine"]]+=1
        else:
            worst=min(correct[e] for e in engines)
            if worst>best:
                best,result=worst,t
    return result


def study(dataset, field):
    rows,records,on,vo,v2=dataset
    result={v:Counter(planned_named=0,planned_open=0,positive_folds=0,folds=0,strict_top1=0,
                      accepted_correct_named=0,accepted_wrong_named=0,open_as_named=0) for v in ("v2","v3")}
    for group in sorted({r[field] for r in rows}):
        train=[i for i,r in enumerate(rows) if r[field]!=group]
        test=[i for i,r in enumerate(rows) if r[field]==group]
        raw=calibrate_cues(train,rows,(on,vo),records)
        inner={}
        for family in sorted({rows[i]["voice_family"] for i in train}):
            subset=[i for i in train if rows[i]["voice_family"]!=family]
            values=calibrate_cues(subset,rows,(on,vo),records)
            inner.update({i:values[i] for i in train if rows[i]["voice_family"]==family})
        train_rows=[rows[i] for i in train]
        selected,_=acoustic.fit(train_rows,[inner[i] for i in train])
        locks={"v2":fit_v2(train_rows,[v2[i] for i in train]),"v3":selected}
        for ver,features,decide in (("v2",v2,acoustic.ctc.decide),("v3",raw,acoustic.decide)):
            counts=result[ver]
            counts["folds"]+=1
            counts["positive_folds"]+=int(locks[ver] is not None)
            for i in test:
                truth=rows[i]["condition_id"]
                pred=decide(features[i],locks[ver])[0] if locks[ver] is not None else "UNKNOWN"
                named=truth in acoustic.NAMED
                counts["planned_named" if named else "planned_open"]+=1
                counts["strict_top1"]+=int(named and features[i]["winner"]==truth and features[i]["margin"]>0)
                counts["accepted_correct_named"]+=int(named and truth==pred)
                counts["accepted_wrong_named"]+=int(pred in acoustic.NAMED and pred!=truth)
                counts["open_as_named"]+=int(not named and pred in acoustic.NAMED)
    return {k:dict(v) for k,v in result.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("first",type=Path)
    p.add_argument("second",type=Path)
    a=p.parse_args()
    data=load((a.first,a.second))
    print(json.dumps({k:study(data,k) for k in ("voice_family","batch","engine")},
                     indent=2,sort_keys=True))
