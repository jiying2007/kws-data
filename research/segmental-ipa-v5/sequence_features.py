"""NumPy inference for frozen developer CTC emissions on actual PCM and original XLSR logits."""
from pathlib import Path
import json
import numpy as np
NAMES=('MERO','MIRO','NERO','MEMO','VOSEN','BOSEN_S','VOZEN','BOSEN_Z')
PHONES=('_','hh','ey','m','n','eh','r','ow','iy','s','z','v','b','ax','aa','ae','aw','ay','d','er','f','ih','k','l','p','sh','t','uh','uw','dh','w')
WORDS=((1,2,3,5,6,7),(1,2,3,8,6,7),(1,2,4,5,6,7),(1,2,3,5,3,7),(1,2,11,7,9,13,4),(1,2,12,7,9,13,4),(1,2,11,7,10,13,4),(1,2,12,7,10,13,4))
def inputs(mel,logits):
    raw=np.asarray(logits,dtype=np.float32)
    if raw.ndim!=2 or raw.shape[1]!=392 or abs(len(raw)*2-len(mel))>4:raise ValueError('PCM/XLSR geometry')
    rel=np.clip((raw-raw.mean(1,keepdims=True))/3.,-6.,8.)
    ix=np.clip(np.rint((np.arange(len(mel))-.75)/2).astype(int),0,len(raw)-1)
    return np.concatenate([mel,rel[ix]],axis=1).astype('float32')
def conv(x,w,b,dilation,stride):
    size=w.shape[-1]
    radius=((size-1)*dilation)//2
    padded=np.pad(x,((radius,radius),(0,0)))
    offsets=np.arange(0,len(x),stride)[:,None]+np.arange(size)*dilation
    window=padded[offsets].reshape(len(offsets),-1)
    return window@w.transpose(2,1,0).reshape(window.shape[1],-1)+b
def silu(x):return x/(1+np.exp(-np.clip(x,-50.,50.)))
def emit(x,w):
    a=silu(conv(x,w['first.weight'],w['first.bias'],1,2))
    for i,d in enumerate([1,2,4]):
        base='convs.'+str(i)
        z=conv(a,w[base+'.0.weight'],w[base+'.0.bias'],d,1)
        j=z.reshape(len(z),8,-1)
        mu=j.mean(axis=(0,2),keepdims=True);var=((j-mu)**2).mean(axis=(0,2),keepdims=True)
        q=((j-mu)/np.sqrt(var+1.e-5)).reshape(z.shape)
        z=q*w[base+'.1.weight']+w[base+'.1.bias']
        a=a+.5*silu(z)
    z=a@w['out.weight'].T+w['out.bias'];z-=z.max(axis=1,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1,keepdims=True))
def graph_scores(lp,words):
    lengths=np.array([2*len(w)+1 for w in words])
    padded=np.zeros((len(words),lengths.max()),int)
    for j,w in enumerate(words):padded[j,1:2*len(w):2]=w
    possible=(padded[:,2:]!=padded[:,:-2])&(padded[:,2:]!=0)
    a=np.full(padded.shape,-1.e4);a[:,0]=0.
    for frame in lp:
        b=a.copy();b[:,1:]=np.logaddexp(b[:,1:],a[:,:-1])
        b[:,2:]=np.logaddexp(b[:,2:],np.where(possible,a[:,:-2],-1.e4))
        a=b+frame[padded]
    ix=np.arange(len(words));return np.logaddexp(a[ix,lengths-1],a[ix,lengths-2])
def sequence_evidence(x,weights,open_sequences):
    if not open_sequences:raise ValueError('missing frozen open competitors')
    opens=tuple(tuple(w) for w in open_sequences)
    graphs=WORDS+opens+tuple(w[2:] for w in WORDS)+tuple(w[:-1] for w in WORDS)
    graph=tuple(dict.fromkeys(graphs))
    z=emit(x,weights)
    out=dict(zip(graph,graph_scores(z,graph)))
    return {'scores':[float(out[w]) for w in WORDS],'open':float(max(out[w] for w in opens)),
            'no_hey':[float(out[w[2:]]) for w in WORDS],'no_tail':[float(out[w[:-1]]) for w in WORDS],'frames':len(z)}
