"""Candidate-independent measurements of whole phrases and specific phone contrasts."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'aligned-ipa-v2'))
import scoring as ctc
NAMES=ctc.NAMED
AXES=('open','family','mn','rm','ie','vb','sz')
FREQ=np.fft.rfftfreq(512,1/16000)
BINS=np.array([50,160,280,420,600,800,1050,1350,1700,2100,2550,3100,3800,4700,5800,7200,8000])
def acoustic_spectrum(wave):
    x=np.asarray(wave,np.float64)
    x=x/(max(abs(x).max(),1e-8))
    offsets=np.arange(0,len(x),80)
    index=offsets[:,None]+np.arange(-200,200)
    frames=np.where((index>=0)&(index<len(x)),x[np.clip(index,0,len(x)-1)],0)
    tapered=frames*np.hanning(400)
    energy=np.abs(np.fft.rfft(tapered,n=512))**2
    powers=np.column_stack([energy[:,(FREQ>=a)&(FREQ<b)].mean(axis=1) for a,b in zip(BINS,BINS[1:])])
    logband=np.log(np.maximum(powers,1e-7))
    total=np.log(np.maximum((frames*frames).mean(axis=1),1e-8))
    ac=np.fft.irfft(abs(np.fft.rfft(tapered,n=1024))**2,n=1024)
    periodic=ac[:,30:190].max(axis=1)/np.maximum(1e-8,ac[:,0])
    zcr=np.diff(np.signbit(frames),axis=1).mean(axis=1)
    high=energy[:,(FREQ>=3500)&(FREQ<7950)]
    low=energy[:,(FREQ>=50)&(FREQ<1000)]
    db=10*np.log10((low.sum(axis=1)+1.e-7)/(high.sum(axis=1)+1.e-7))
    flat=np.log(np.maximum(high,1e-8)).mean(axis=1)-np.log(np.maximum(np.mean(high,axis=1),1e-8))
    centered=logband-logband.mean(axis=1,keepdims=True)
    return offsets/16000,np.column_stack((centered,total,periodic,zcr,db,flat)),high.mean(axis=1)
def pooled(m,t,center,radius):
    mask=abs(t-center)<=radius
    return np.median(m[mask],axis=0) if mask.any() else m[np.argmin(abs(t-center))]
def finite(v):
    return np.nan_to_num(np.asarray(v),nan=0.,neginf=-100.,posinf=100.).clip(-100,100)
def build(wave, logits, labels, opens):
    lp=logits-logsumexp(logits,axis=1,keepdims=True)
    t,m,high=acoustic_spectrum(wave)
    t2=.0125+np.arange(len(lp))*.020
    v2=ctc.features(logits,labels,opens)
    frames=len(lp)
    named=finite([v2['named_log_probabilities'][k] / frames for k in NAMES])
    loc=finite([v2['locator_rank_scores'][k] / frames for k in NAMES])
    exact={};anchors=[]
    def score(ph):
        if ph not in exact:exact[ph]=ctc.path_score(lp,labels,ph)
        return exact[ph]
    peaks=[]; tails=[];starts=[]
    for k in NAMES:
        w=ctc.P['phones'][k]; pieces=['h','eɪ',*ctc.P['name_phones'][k]]
        b=np.cumsum([0,*map(len,pieces)])
        trace=ctc.path_score(lp,labels,w,trace=True)
        centers=[];pks=[]
        for start,end in zip(b,b[1:]):
            times=[j for a,c,j,_ in trace if c>start and a<end]
            centers.append(.0125+.020*(np.median(times) if times else len(lp)/2))
            pks.append(np.log(max(1e-10,ctc.evidence_at(lp,trace,start,end))))
        anchors.append(centers);peaks.append(pks)
        tails.append((score(w)-score(w[:-len(pieces[-1])]))/frames)
        starts.append((v2['locator_rank_scores'][k]-score(w[3:]))/frames)
    c=np.array([np.median([anchors[i][j] for i in range(4)],axis=0) for j in range(6)])
    s=np.array([np.median([anchors[i][j] for i in range(4,8)],axis=0) for j in range(7)])
    def post(phones,center,r=.058):
        mask=abs(t2-center)<=r
        if not np.any(mask):mask[np.argmin(abs(t2-center))]=True
        return np.array([logsumexp(lp[np.ix_(mask,np.array([v in symbols for v in labels]))])-np.log(sum(mask)) for symbols in phones])
    def local(center,left,right,phones):
        near=pooled(m,t,center,.030); prev=pooled(m,t,left,.030);nex=pooled(m,t,right,.030)
        # Each measurement compares the candidate interval to its local context.
        return np.r_[near,near-prev,near-nex,post(phones,center)]
    def rel(a,b):
        z=np.array([v2['locator_rank_scores'][k] for k in NAMES]);return np.clip(logsumexp(z[a])-logsumexp(z[b]),-35,35)
    rhot=[('m',),('n','ŋ'),('r','ɹ','l','ɾ'),('b','v'),('i','ɪ'),('ɛ','e','æ'),('o','oʊ','u')]
    fric=[('s','ʃ'),('z','ʒ'),('v','f','ð'),('b','p'),('ə','ʌ'),('n','ŋ')]
    onset=local(c[2],c[1],c[3],rhot)
    medial=local(c[4],c[3],c[5],rhot)
    vowel=local(c[3],c[2],c[4],rhot)
    vb=local(s[2],s[1],s[3],fric)
    # Locate frication from waveform energy in the vowel-to-schwa window.
    near=(t>=s[3]-.02)&(t<=s[5]+.035)
    if not np.any(near):near[np.argmin(abs(t-s[4]))]=True
    peak=np.flatnonzero(near)[np.argmax(high[near])]
    core=(abs(t-t[peak])<=.075)&(high>=max(1e-12,high[peak]*.22))
    if not core.any():core[peak]=True
    sz=local(s[4],s[3],s[5],fric)
    fric_stats=np.r_[np.quantile(m[core,-5:],[.1,.5,.9],axis=0).ravel(),core.sum()*.005,s[4]-s[3],s[5]-s[4]]
    openscore=max(v2['open_log_probabilities'].values())/frames
    wi=int(loc.argmax());pk=peaks[wi]; 
    active=t[m[:,-5]>m[:,-5].max()-6.9]
    fpost=post(fric,max(s[3],s[4]),.080)
    op=np.r_[named.max(),loc.max(),named.max()-openscore,loc.max()-openscore,openscore,finite([tails[wi],starts[wi]]),
             pk[:2],pk[-1],np.mean(pk[2:]),min(pk[2:]),(active[-1]-active[0]) if len(active)>1 else 0,
             (anchors[wi][-1]-anchors[wi][2]), max(tails),max(starts)]
    family=np.r_[rel([4,5,6,7],[0,1,2,3]),fpost,fric_stats,pooled(m,t,s[5],.055),pooled(m,t,c[5],.045)]
    return {k:finite(v) for k,v in dict(open=op,family=family,
       mn=np.r_[rel([2],[0]),onset],rm=np.r_[rel([3],[0]),medial],
       ie=np.r_[rel([1],[0]),vowel],vb=np.r_[rel([4,6],[5,7]),vb],
       sz=np.r_[rel([6,7],[4,5]),sz,fric_stats]).items()}, v2
