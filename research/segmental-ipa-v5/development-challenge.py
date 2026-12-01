"""Score a committed development model once on anonymous ESPnet controls, then join labels."""
import argparse
from collections import Counter
import hashlib,importlib.util,json,sys,wave
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[2]
D=BASE/"round4"
READBACK=D/"native/espnet36/read_native.py"
GRAMMAR=D/"sources/backup/challenge-open-phones.json"
DESIGN=D/"sources/backup/challenge-reserve.json"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def checked(path,pin):assert sha(path)==pin,path;return json.loads(path.read_bytes())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def save(path,obj):
    with path.open("x") as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
def predict(a):
    freeze=checked(a.freeze,a.freeze_sha256)
    assert freeze['purpose']=='single prospective ESPnet 36 development panel'
    assert sha(READBACK)==freeze['reader_sha256']=='22a75e1ef1847d6a269c5ee55e304199b11f1f179e9712110bc4381376602861'
    assert freeze['source_design_sha256']==sha(DESIGN)
    assert freeze['worker_sha256']=='2e6acd8037886a95fa507d3b26edfb661afaa2197d90c65d682bd13b75e4fe06'
    grammar=checked(GRAMMAR,'4b4c2d3829f7c0fd0c9374afbb42f03a779e5ef930c04bbb35fa16f3bcc440b6')
    assert freeze['common_grammar_sha256']==sha(GRAMMAR)
    sys.path.insert(0,str(a.model));sc=module('locked_development_scorer',a.model/'acoustic.py')
    assert sc.scorer_hash()==freeze['scorer_sha256']
    pcms,captured,frames,raw=module('espnet_anonymous_native',READBACK).verify_native(a.stage,a.manifest_sha256,a.enrollment_sha256,a.receipt,a.receipt_sha256)
    assert len(pcms)==len(captured)==len(frames)==36 and set(pcms)==set(captured)==set(frames)
    for provider,pin in freeze['native_initialization_sha256'].items():assert sha(a.stage/'observations'/provider/'model-lock.json')==pin
    native_vocab=a.stage/'weights/phoneme/vocab.json';tokens,labels=sc.ctc.vocabulary(native_vocab)
    vocab=json.loads(native_vocab.read_bytes());ordered=tuple(sorted(vocab,key=vocab.__getitem__))
    assert ordered==raw and len(ordered)==len(labels)==392
    preds=[]
    for i,ph in pcms.items():
        p=a.stage/'observations/phoneme'/(i+'.f32');buf=p.read_bytes();assert hashlib.sha256(buf).hexdigest()==frames[i]
        logits=np.frombuffer(buf,'<f4').reshape(-1,len(labels))
        with wave.open(str(a.stage/'controls/blind'/(i+'.wav'))) as s:b=s.readframes(s.getnframes())
        assert hashlib.sha256(b).hexdigest()==ph
        f=sc.project(sc.prepare(np.frombuffer(b,'<i2').astype(float)/32768,logits,labels,grammar))
        dec,open_id=sc.decide(f,freeze['thresholds'])
        preds.append(dict(id=i,pcm=ph,receipts=captured[i],decision=dec,open_id=open_id,features=f))
    a.output.mkdir(parents=True,exist_ok=True)
    save(a.output/'anonymous-predictions.json',dict(freeze_sha256=sha(a.freeze),complete=36,native_receipts=144,named=list(sc.NAMED),rows=preds))
def reveal(a):
    freeze=checked(a.freeze,a.freeze_sha256);p=a.output/'anonymous-predictions.json'
    predictions=json.loads(p.read_bytes());assert predictions['complete']==36 and predictions['native_receipts']==144 and predictions['freeze_sha256']==sha(a.freeze)
    labels={r['id']:r for r in checked(DESIGN,freeze['source_design_sha256'])['rows']}
    assert len(labels)==36 and set(labels)=={r['id'] for r in predictions['rows']}
    names=predictions['named'];rows=[{**r,'truth':labels[r['id']]['label'],'speed':labels[r['id']]['duration_multiplier']} for r in predictions['rows']]
    def counts(rr):
        good=Counter(r['truth'] for r in rr if r['truth']==r['decision'] and r['truth'] in names)
        false=Counter(r['decision'] for r in rr if r['decision'] in names and r['truth']!=r['decision'])
        return dict(n=len(rr),planned=dict(Counter(r['truth'] for r in rr)),correct={k:good[k] for k in names},wrong_named=sum(false.values()),
                    incorrect_target={k:false[k] for k in ['MERO','VOSEN']},non_target_denominator={k:sum(r['truth']!=k for r in rr) for k in ['MERO','VOSEN']},
                    open_as_named=sum(r['truth'] not in names and r['decision'] in names for r in rr),decisions=dict(Counter(r['decision'] for r in rr)))
    save(a.output/'private-joined.json',dict(rows=rows))
    save(a.output/'summary.json',dict(purpose=freeze['purpose'],scorer_sha256=freeze['scorer_sha256'],predictions_sha256=sha(p),
                                          all=counts(rows),by_speed={str(s):counts([r for r in rows if r['speed']==s]) for s in sorted({r['speed'] for r in rows})}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['predict','reveal'])
    for k in ['freeze','stage','model','receipt','output']:p.add_argument('--'+k,type=Path,required=k in ['freeze','output'])
    for k in ['freeze-sha256','manifest-sha256','enrollment-sha256','receipt-sha256']:p.add_argument('--'+k,required=k=='freeze-sha256')
    a=p.parse_args();{'predict':predict,'reveal':reveal}[a.operation](a)
