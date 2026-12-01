"""Frozen registration and acoustic decision functions for segmental verification."""
from collections import Counter
from functools import lru_cache
import json,math
from pathlib import Path
import numpy as np
import verification as segment
import articulation
import multiview
import formants
import sequence_features
import importlib.util
spec=importlib.util.spec_from_file_location("registered_onset", segment.ROOT/"acoustic-ipa-v3/onset.py")
onset=importlib.util.module_from_spec(spec)
spec.loader.exec_module(onset)
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
REGISTRY=HERE/"protocol.json"
P=json.loads(REGISTRY.read_bytes()) if REGISTRY.exists() else {}
NAMED=segment.NAMES
ctc=segment.ctc
require=ctc.require
def scorer_hash():
    local=["acoustic.py","verification.py","articulation.py","multiview.py","formants.py","sequence_features.py","evaluate.py","protocol.json","phone.npz","local.json","articulation-parameters.json","sequence.npz","sequence-graph.json"]
    inherited=["contrast.py","emissions.py","phone_model.py"]
    return ctc.object_hash(dict(ctc=ctc.scorer_hash(),onset=ctc.file_hash(Path(onset.__file__)),components={p:ctc.file_hash(HERE/p) for p in local},
                                context={p:ctc.file_hash(segment.ROOT/"contrastive-ipa-v4"/p) for p in inherited}))
@lru_cache(maxsize=1)
def parameters():
    with np.load(HERE/"phone.npz",allow_pickle=False) as model:
        phone={k:model[k] for k in model.files}
    cues=json.loads((HERE/"local.json").read_bytes())
    cues={k:[np.asarray(a) for a in q] for k,q in cues.items()}
    art=json.loads((HERE/"articulation-parameters.json").read_bytes())
    with np.load(HERE/"sequence.npz",allow_pickle=False) as f:seq={k:f[k] for k in f.files}
    graph=json.loads((HERE/"sequence-graph.json").read_bytes());require(tuple(graph["class_order"])==NAMED,"lexicon order")
    return phone,cues,art,seq,graph["open_sequences"]
def prepare(pcm,logits,labels,open_phones):
    require(len(pcm)>=400 and np.isfinite(pcm).all() and logits.shape==((len(pcm)-400)//320+1,len(labels)) and np.isfinite(logits).all(),"finite native PCM and frame geometry")
    if abs(pcm).max()<1.e-6 or len(logits)<8:return None
    mel=segment.phone_model.waveform(pcm)
    # Match the registered float16 compressed development feature cache, including deterministic rounding.
    z=segment.emissions.base_features(mel,logits).astype('float16')
    local=segment.local_frames(mel,logits,labels).astype('float16').astype('float32')
    native,native_row=segment.native_measure(logits,labels,open_phones,full=True)
    native_row["open_max"]=float(max(native_row["open_log_probabilities"].values()))
    nn,cues,art,seq,open_graph=parameters()
    matrix=segment.bundle(z,local,native,open_phones,nn,cues)
    raw_contrasts=segment.contrast.build(pcm,logits,labels,open_phones)[0]
    physical=onset.acoustic_features(pcm,logits-logsumexp(logits,axis=1,keepdims=True),labels)
    relative=formants.vector(pcm,logits,labels)
    axes=articulation.combine((raw_contrasts,physical,relative),matrix,art,1.)
    sequence=sequence_features.sequence_evidence(sequence_features.inputs(mel,logits),seq,open_graph)
    ratio,rule,trust=P["combination"]
    winner,margin,eligible=multiview.measurable(matrix,axes,sequence,native_row,NAMED,ratio,rule,trust)
    return dict(winner=winner,margin=float(margin),eligible=bool(eligible),open_id=native_row["open_id"],
                phonetic_contrasts=axes,temporal_scores=list(map(float,sequence["scores"])),
                temporal_open_score=float(sequence["open"]),native_open_score=float(native_row["open_max"]))
def project(measured):
    if measured is None:return dict(winner=None,margin=-1.e9,eligible=False,open_id=None)
    return measured
def decide(f,lock):
    if f["open_id"]:return "OTHER",f["open_id"]
    if f["eligible"] and f["winner"] is not None and f["margin"]>=lock[f["winner"]]:return f["winner"],None
    return "UNKNOWN",None
def fit(rows,features):
    require(len(rows)==len(features)>0,"all planned calibration observations")
    engine=sorted({r["engine"] for r in rows});retained=Counter();thresholds={};nopts=[]
    for label in NAMED:
        good=[]
        for cut in segment.GRID:
            batch=[r for r,x in zip(rows,features,strict=True) if x["eligible"] and not x["open_id"] and x["winner"]==label and x["margin"]>=cut]
            if all(r["condition_id"]==label for r in batch):
                good.append((cut,Counter(r["engine"] for r in batch)))
        if not good:return None,{"grid_combinations":len(segment.GRID)**8,"zero_false_accept_combinations":0,"best_worst_engine_named_support":0}
        thresholds[label],support=good[0];retained.update(support);nopts.append(len(good))
    worst=min(retained[e] for e in engine)
    return thresholds if worst else None,{"grid_combinations":len(segment.GRID)**8,"zero_false_accept_combinations":math.prod(nopts),"best_worst_engine_named_support":worst}
