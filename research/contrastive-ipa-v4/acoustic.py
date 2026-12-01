"""Frozen waveform and phoneme-emission scorer for the two synthetic research tracks."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
import json
from scipy.special import logsumexp
import contrast
import phone_model
import emissions
import heads
import importlib.util
spec=importlib.util.spec_from_file_location('prior_local_onset',Path(__file__).resolve().parents[1]/'acoustic-ipa-v3/onset.py')
onset=importlib.util.module_from_spec(spec)
spec.loader.exec_module(onset)

HERE=Path(__file__).resolve().parent
REGISTRY=HERE/'protocol.json'
P=json.loads(REGISTRY.read_bytes()) if REGISTRY.exists() else {}
ctc=contrast.ctc
NAMED=ctc.NAMED
file_hash,object_hash,require=ctc.file_hash,ctc.object_hash,ctc.require
def scorer_hash():
    members=('acoustic.py','evaluate.py','contrast.py','heads.py','phone_model.py','emissions.py','protocol.json','phone-parameters.npz','contrast-parameters.json','wave-parameters.npz')
    return object_hash({'ctc':ctc.scorer_hash(),'local_onset':file_hash(Path(onset.__file__)),**{k:file_hash(HERE/k) for k in members}})
@lru_cache(maxsize=1)
def weights():
    with np.load(HERE/'phone-parameters.npz',allow_pickle=False) as f: phone={k:f[k] for k in f.files}
    raw=json.loads((HERE/'contrast-parameters.json').read_bytes())
    with np.load(HERE/'wave-parameters.npz',allow_pickle=False) as f: wave={k:f[k] for k in f.files}
    return phone,wave,{k:[np.array(v) for v in values] for k,values in raw.items()}
def phone_measurement(pcm,logits,labels,opens,params,wave_params,onset_params):
    mel=phone_model.waveform(pcm)
    emission=emissions.apply(emissions.base_features(mel,logits),params)
    words=[phone_model.canonical(k) for k in NAMED]
    variants=words+[w[2:] for w in words]+[w[:-1] for w in words]+[w[:4] for w in words]+[w[:5] for w in words]+[w[:2] for w in words]
    lex=[q for words0 in opens.values() for txt in words0 if (q:=phone_model.open_sequence(txt)) is not None]
    scores=emissions.forced_many(emission,variants+lex)
    wave=emissions.forced_many(phone_model.apply(mel,wave_params),words)
    physical=onset.acoustic_features(pcm,logits-logsumexp(logits,axis=1,keepdims=True),labels)
    mean,scale,coef=onset_params
    vb=float(((physical-mean)/scale)@coef) if physical is not None else 0.
    wave_values=np.array([wave[k] for k in words])
    names=np.array([scores[k] for k in words]);full=names.max()
    return {'scores':names,'onset':vb,'wave_sz':float(logsumexp(wave_values[[6,7]])-logsumexp(wave_values[[4,5]])),'registered_open':float((full-max(scores[k] for k in lex))/len(emission)) if lex else -1.e3,'open':float((full-max(v for k,v in scores.items() if k not in words))/len(emission)),
            'uncon':float((full-emission.max(axis=1).sum())/len(emission))}
def prepare(pcm,logits,labels,open_phones):
    require(len(pcm)>=400 and np.isfinite(pcm).all() and np.asarray(logits).shape==((len(pcm)-400)//320+1,len(labels))
            and np.isfinite(logits).all(), 'finite native PCM and frame geometry')
    if len(logits)<7 or np.max(np.abs(pcm)) < 1e-6:
        return None
    f,v2=contrast.build(pcm,logits,labels,open_phones)
    phone,wave,parameters=weights()
    return f,v2,phone_measurement(pcm,logits,labels,open_phones,phone,wave,parameters['special_vb'])
def fusion(f,v2,neural,params,coeff):
    _,_,zz=heads.project({k:np.asarray(x)[None,:] for k,x in f.items()},{k:params[k] for k in heads.AXES})
    z={k:float(v[0]) for k,v in zz.items()}
    native=np.nan_to_num([v2['locator_rank_scores'][k] for k in NAMED],nan=-1.e4,neginf=-1.e4,posinf=0.)
    views=[]
    for logits,scale in [(np.asarray(neural['scores']),coeff[0]),(native,coeff[1])]:
        contrasts={}
        for key,plus,minus in [('mn',[2],[0]),('rm',[3],[0]),('ie',[1],[0]),('vb',[4,6],[5,7]),('sz',[6,7],[4,5]),('family',[4,5,6,7],[0,1,2,3])]:
            contrasts[key]=float(np.clip((logsumexp(logits[plus])-logsumexp(logits[minus]))/7.,-6.,6.))
            z[key]+=scale*contrasts[key]
        views.append(contrasts)
    z['vb']+=P['onset_weight']*float(np.clip(neural['onset'],-6,6))
    z['sz']+=P['wave_voicing_weight']*float(np.clip(neural['wave_sz']/14,-5,5))
    if z['family']>0:
        ranks=np.array([z['vb']-z['sz'],-z['vb']-z['sz'],z['vb']+z['sz'],-z['vb']+z['sz']])*.5
        offset=4
    else:
        ranks=np.array([0.,z['ie'],z['mn'],z['rm']])
        offset=0
    name=NAMED[offset+int(ranks.argmax())]
    margin=float(np.sort(ranks)[-1]-np.sort(ranks)[-2])
    for view,weight in zip(views,(1.,.4),strict=True):
        if offset:
            v,b=view['vb'],view['sz']
            ranks=np.array([v-b,-v-b,v+b,-v+b])*.5
        else:
            ranks=np.array([0.,view['ie'],view['mn'],view['rm']])
        margin-=P['conflict_weight']*weight*(ranks.max()-ranks[NAMED.index(name)-offset])
    return {'winner':name,'margin':float(margin-P['evidence_floor']),'registered_open_margin':neural['registered_open'],'family_margin':abs(z['family']),'complete_open_score':z['open'],
            'complete_deletion_margin':neural['open'],'unconstrained_margin':neural['uncon'],
            'ctc_open_id':v2['open_id'],'phonetic_contrasts':z,'canonical_scores':list(map(float,neural['scores']))}
def project(record):
    if record is None:return {'winner':None,'ctc_open_id':None}
    _,_,p=weights()
    return fusion(*record,p,P['fusion_weights'])
def admissible(f):
    return (f['winner'] is not None and f['ctc_open_id'] is None and (f['complete_open_score']>0 or (f['registered_open_margin']>.15 and f['complete_deletion_margin']>.10 and f['unconstrained_margin']>-.7)) and f['family_margin']>.01
            and f['unconstrained_margin']>-1.25 and f['complete_deletion_margin']>-.30)
def decide(f,lock):
    if admissible(f) and f['margin']>=lock[f['winner']]:
        return f['winner'],None
    return ('OTHER',f['ctc_open_id']) if f['ctc_open_id'] else ('UNKNOWN',None)
def fit(rows,features):
    require(len(rows)==len(features)>0,'calibration denominator')
    engines=sorted({r['engine'] for r in rows});grid=P['margin_grid']
    counts=Counter();thresholds={};feasible={}
    for n in NAMED:
        options=[]
        for t in grid:
            good=Counter();wrong=0
            for r,f in zip(rows,features,strict=True):
                if f['winner']!=n or not admissible(f) or f['margin']<t:continue
                if r['condition_id']==n:good[r['engine']]+=1
                else:wrong+=1
            if not wrong:options.append((t,good))
        if not options:return None,{'grid_combinations':len(grid)**len(NAMED),'zero_false_accept_combinations':0,'best_worst_engine_named_support':0}
        # Ascending grid, named rows can occur in exactly one option list.
        # Each first feasible cut weakly maximizes every engine's retained support.
        thresholds[n],observed=options[0];counts.update(observed);feasible[n]=len(options)
    worst=min(counts[e] for e in engines)
    return (thresholds if worst>0 else None),{'grid_combinations':len(grid)**len(NAMED),
       'zero_false_accept_combinations':int(np.prod(list(feasible.values()),dtype=np.int64)),
       'best_worst_engine_named_support':int(worst)}
