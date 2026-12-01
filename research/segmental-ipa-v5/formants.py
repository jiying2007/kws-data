"""Waveform-measured relative formants for the stressed vowel compared with Hey and the final vowel."""
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import resample_poly
from scipy.special import logsumexp
from verification import ctc
VOWELS=('MERO','MIRO','NERO','MEMO')
def anchor(logit,lab):
    lp=logit-logsumexp(logit,axis=1,keepdims=True)
    full=[]
    for name in VOWELS:
        parts=['h','eɪ',*ctc.P['name_phones'][name]]
        ss=np.cumsum([0,*map(len,parts)])
        tr=ctc.path_score(lp,lab,''.join(parts),trace=True)
        loc=[]
        for a,b in zip(ss,ss[1:]):
            frames=[t for start,end,t,_ in tr if start<b and end>a]
            loc.append(.0125+.02*np.median(frames) if frames else len(lp)/100)
        full.append(loc)
    return np.median(full,axis=0)
def sample_wave(data,hz):
    # Downsampling supplies a consistent 4 kHz upper edge for the vocal-tract envelope.
    y=resample_poly(data,1,2)
    return np.r_[y[0],y[1:]-.965*y[:-1]]
def measure(x,center):
    ix=np.clip(round(center*8000)+np.arange(-144,145),0,len(x)-1)
    w=x[ix]*np.hamming(len(ix));w=w-w.mean()
    cor=np.correlate(w,w,mode='full')[len(w)-1:]
    if cor[0]<1e-12:return np.zeros(10)
    cor[0]*=1.001
    a=np.r_[1,-solve_toeplitz(cor[:12],cor[1:13],check_finite=False)]
    spec=-2*np.log(np.maximum(np.abs(np.fft.rfft(a,512)),1e-8));hz=np.fft.rfftfreq(512,1/8000)
    f=[]
    for l,r in [(180,1000),(1050,3000),(2000,3550)]:
        ok=(hz>=l)&(hz<=r);sel=hz[ok];v=spec[ok]
        f.extend([sel[np.argmax(v)]/1000,(sel@np.exp(v-v.max())/np.exp(v-v.max()).sum())/1000])
    for lo,hi in [(220,380),(430,730),(1350,1800),(2000,2800)]:f.append(np.mean(spec[(hz>=lo)&(hz<hi)])-spec.mean())
    return np.array(f)
def vector(data,logits,lab):
    p=anchor(logits,lab);x=sample_wave(data,16000)
    def local(j):
        gap=np.clip(min(p[j]-p[j-1] if j>0 else .08,p[j+1]-p[j] if j<5 else .08)/2,.013,.036)
        return np.stack([measure(x,p[j]+o*gap) for o in (-1,0,1)])
    hey,stressed,end=local(1),local(3),local(5)
    return np.r_[np.median(stressed,axis=0),np.median(stressed,axis=0)-np.median(hey,axis=0),np.median(stressed,axis=0)-np.median(end,axis=0),stressed[2]-stressed[0]]
