"""Dense English-phone evidence from local PCM and unmodified XLSR logits."""
from __future__ import annotations
import numpy as np
from phone_model import PHONES, waveform
# ±60 ms wav2vec context helps recover the phone evidence between CTC peaks.
SHIFT=np.array([-3,-1,0,1,3])
WAVE_SHIFT=np.array([-6,-3,0,3,6])
def base_features(mel, logits):
    logits=np.asarray(logits,np.float32)
    t=(np.arange(len(logits))*.02+.0125)
    wi=(np.rint(t*100).astype(int)[:,None]+WAVE_SHIFT).clip(0,len(mel)-1)
    wi=mel[wi].reshape(len(t),-1)
    # Removing the per-frame common offset preserves the nonblank phonetic contrasts.
    lp=logits-logits.mean(axis=1,keepdims=True)
    lp=np.clip(lp/3.,-6.,8.)
    ti=(np.arange(len(t))[:,None]+SHIFT).clip(0,len(t)-1)
    return np.concatenate([wi,lp[ti].reshape(len(t),-1)],axis=1)
def apply(feat,pars):
    a=(feat-pars['mean'])/pars['scale']
    for i in range(3):
        a=a@pars['w'+str(i)]+pars['b'+str(i)]
        if i<2:a=np.maximum(a,0)
    a-=a.max(axis=1,keepdims=True)
    a-=np.log(np.exp(a).sum(axis=1,keepdims=True))
    return a
def forced_many(lp,phrases):
    """Forward over canonical phones with optional boundary silences; all words share emissions."""
    unique=list(dict.fromkeys(phrases))
    L=max(map(len,unique))*2+1;M=len(unique)
    seqs=np.zeros((M,L),int);ends=[]
    for n,seq in enumerate(unique):
        seqs[n,1:2*len(seq):2]=[PHONES.index(q) for q in seq]
        ends.append(2*len(seq))
    ends=np.array(ends);ii=np.arange(M)
    v=np.full((M,L),-1e4);v[:,0]=0.
    for step in lp:
        prev=v.copy()
        prev[:,1:]=np.logaddexp(prev[:,1:],v[:,:-1]-.5)
        prev[:,3::2]=np.logaddexp(prev[:,3::2],v[:,1:-2:2]-.5)
        v=prev+step[seqs]
    return dict(zip(unique,np.logaddexp(v[ii,ends],v[ii,ends-1])))
