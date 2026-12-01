"""Short-context phone measurements learned on generated English phone segments."""
import numpy as np
from pathlib import Path
import json
from functools import lru_cache
PHONES="_ hh ey m n eh r ow iy s z v b ax aa ae aw ay d er f ih k l p sh t uh uw".split()
ESPEAK={"_":"_","_:":"_","h":"hh","eI":"ey","0":"aa","3:":"er","E":"eh","I":"ih","U":"uh","a":"ae","aI":"ay","aU":"aw","i:":"iy","oU":"ow","u:":"uw","@":"ax","S":"sh"}
MEL=36
BINS=np.fft.rfftfreq(512,1/16000)
hz=700*(np.exp(np.linspace(np.log1p(50/700),np.log1p(7800/700),MEL+2))-1)
BANK=np.stack([np.maximum(0,np.minimum((BINS-a)/(b-a),(c-BINS)/(c-b))) for a,b,c in zip(hz,hz[1:],hz[2:])],axis=1)
BANK/=BANK.sum(axis=0)
WINDOW=np.hanning(400)
OFFSETS=np.array([-8,-4,-2,0,2,4,8])
def waveform(x):
    x=np.asarray(x,dtype=np.float64);x=x/(abs(x).max()+1e-9)
    x=np.pad(x,(200,200))
    frames=np.lib.stride_tricks.sliding_window_view(x,400)[::160]
    ps=abs(np.fft.rfft(frames*WINDOW,512))**2
    en=10*np.log10(np.maximum(ps@BANK,1e-9))
    en=np.maximum(en,en.max()-80.)
    # Retain formant shape while reducing channel slope and pitch coloration.
    act=en.max(axis=1)>en.max()-42.
    centered=en-en[act].mean(axis=0)*.35
    centered-=centered.max()
    return (centered/20.).astype(np.float32)
def patch(x):
    idx=(np.arange(len(x))[:,None]+OFFSETS).clip(0,len(x)-1)
    return x[idx].reshape(len(x),-1)
def trace_target(x,trace,engine):
    tids=np.arange(len(x))*10
    ts=[q[1] for q in trace]
    if engine=='espeak-ng-formant':
        arr=np.array([PHONES.index(ESPEAK.get(q[0].lstrip("'"),q[0])) for q in trace])
        idx=np.searchsorted(ts,tids,side="right")-1
    else:
        arr=np.array([PHONES.index('_' if q[0]=='pau' else q[0]) for q in trace])
        idx=np.searchsorted(ts,tids)
    lo=(idx>=0)&(idx<len(arr))
    target=np.where(lo,arr[idx.clip(0,len(arr)-1)],0)
    return target.astype('int16')
def apply(x,params):
    a=patch(x)
    for i in range(3):
        a=a@params['w'+str(i)]+params['b'+str(i)]
        if i<2:a=np.maximum(a,0)
    a-=a.max(axis=1,keepdims=True)
    a-=np.log(np.exp(a).sum(axis=1,keepdims=True))
    return a
def canonical(w):
    return ('hh','ey',*{
      'MERO':('m','eh','r','ow'),'MIRO':('m','iy','r','ow'),'NERO':('n','eh','r','ow'),'MEMO':('m','eh','m','ow'),
      'VOSEN':('v','ow','s','ax','n'),'BOSEN_S':('b','ow','s','ax','n'),'VOZEN':('v','ow','z','ax','n'),'BOSEN_Z':('b','ow','z','ax','n')}[w])
def forced(emit, seq):
    """Log-sum forward over required phone states and optional intervening silence."""
    toks=[0]
    for sym in seq:toks.extend((PHONES.index(sym),0))
    logits=emit[:,toks];n=len(toks)
    v=np.full(n,-1e3,np.float64);v[0]=0.
    for x in logits:
        prev=v.copy();prev[1:]=np.logaddexp(prev[1:],v[:-1]-.5)
        prev[3::2]=np.logaddexp(prev[3::2],v[1:-2:2]-.5)
        v=x+prev
    return float(np.logaddexp(v[-1],v[-2]))

# Open competitors project into this developer phone inventory only when all
# symbols have an acoustic output. The inherited exact XLSR graph always keeps
# the full registered spelling, including when this auxiliary inventory lacks it.
OPEN_PHONES={'aʊ':'aw','aɪ':'ay','oʊ':'ow','eɪ':'ey','ʃ':'sh','ʌ':'ax','ə':'ax',
             'ɛ':'eh','æ':'ae','ɑ':'aa','ɔ':'aa','ɪ':'ih','i':'iy','u':'uw',
             'ʊ':'uh','ɜ':'er','ɚ':'er','ɹ':'r','h':'hh',**{x:x for x in ['m','n','r','s','z','v','b','d','f','k','l','p','t']}}
def open_sequence(text):
    clean=text.replace('ː','').replace('ˈ','').replace(' ','')
    out=[]
    while clean:
        sym=next((k for k in OPEN_PHONES if clean.startswith(k)),None)
        if sym is None:return None
        out.append(OPEN_PHONES[sym]);clean=clean[len(sym):]
    return tuple(out) or None
