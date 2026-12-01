"""Segmental English-phone sequence and localized-contrast measurements."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"contrastive-ipa-v4"))
import phone_model
import emissions
import contrast
ctc=contrast.ctc
NAMES=tuple(ctc.NAMED)
PHONES=tuple(phone_model.PHONES)+("g","w","th","dh","y","ch","ng","zh","other")
P_INDEX={s:i for i,s in enumerate(PHONES)}
WORDS=tuple(phone_model.canonical(k) for k in NAMES)
AXES={"mn":("m","n"),"rm":("r","m"),"ie":("eh","iy"),"vb":("b","v"),"sz":("s","z")}
AXIS_POS=((("mn",2),("rm",4),("ie",3)),(("vb",2),("sz",4)))
GRID=(-100,-6,-4,-3,-2,-1,-.5,0,.5,1,1.5,2,3,4,5,6,8,12,20,1000000)
@lru_cache(None)
def phrase_indices(phrases):
    arr=np.zeros((len(phrases),max(map(len,phrases))*2+1),dtype=int)
    length=np.array([len(q)*2 for q in phrases])
    for i,seq in enumerate(phrases):
        arr[i,1:2*len(seq):2]=[P_INDEX[q] for q in seq]
    return arr,length
def graph_scores(lp,phrases):
    phrases=tuple(dict.fromkeys(phrases));arr,end=phrase_indices(phrases)
    v=np.full(arr.shape,-1.e4);v[:,0]=0
    for row in lp:
        pre=v.copy();pre[:,1:]=np.logaddexp(pre[:,1:],v[:,:-1]-.5)
        pre[:,3::2]=np.logaddexp(pre[:,3::2],v[:,1:-2:2]-.5)
        v=pre+row[arr]
    i=np.arange(len(phrases))
    return dict(zip(phrases,np.logaddexp(v[i,end],v[i,end-1])))
def word_spans(lp):
    a,end=phrase_indices(WORDS);nword,states=a.shape
    v=np.full(a.shape,-1.e4);v[:,0]=0
    links=[]
    for row in lp:
        b=np.full_like(v,-1.e4);c=b.copy()
        b[:,1:]=v[:,:-1]-.5
        c[:,3::2]=v[:,1:-2:2]-.5
        scores=np.stack([v,b,c]);links.append(np.argmax(scores,axis=0))
        v=scores.max(axis=0)+row[a]
    k=np.arange(nword);cur=end-(v[k,end-1]>v[k,end]);paths=[]
    for back in reversed(links):
        paths.append(cur.copy());cur=cur-back[k,cur]
    seq=np.stack(paths[::-1],axis=1)
    return [[np.flatnonzero(seq[i]==j*2+1) for j in range(len(w))] for i,w in enumerate(WORDS)]
def segment_signature(local,time_index):
    ix=np.asarray(time_index)
    if not len(ix):
        return np.zeros(local.shape[1]*5+1)
    mid=int((ix[0]+ix[-1])//2);lo=max(ix[0],mid-2);hi=min(ix[-1],mid+2)
    center=local[lo:hi+1].mean(axis=0)
    left=local[max(0,ix[0]-4):ix[0]+1].mean(axis=0)
    right=local[ix[-1]:ix[-1]+5].mean(axis=0)
    return np.r_[center,local[ix].max(axis=0),local[ix].mean(axis=0),center-left,center-right,np.log1p(len(ix))]
def local_frames(mel,logits,labels):
    idx=np.rint(1.25+2*np.arange(len(logits))).astype(int).clip(0,len(mel)-1)
    m=mel[idx]
    lp=logits-logsumexp(logits,axis=1,keepdims=True)
    f=local_phone_indices(tuple(labels))
    evidence=np.column_stack([lp[:,inds].max(axis=1) if inds else np.full(len(lp),-20.) for inds in f])
    return np.column_stack([m,m-m.mean(axis=0),np.maximum(-12.,evidence)/4.]).astype('float32')
@lru_cache(None)
def local_phone_indices(labels):
    choices=[('m',),('n','ŋ'),('r','ɹ','ɾ'),('i','iː','ɪ'),('ɛ','e','æ'),('v','f'),('b','p'),('s','ʃ'),('z','ʒ'),('o','oʊ','ɔ'),('ə','ʌ'),('h','ɦ'),('eɪ','e')]
    return [tuple(i for i,s in enumerate(labels) if s in vals) for vals in choices]
def local_logit(x,pars):
    mean,sd,bias,coef=pars
    return float(((x-mean)/sd)@coef+bias)
def native_measure(logits,labels,opens,full=False):
    r=ctc.features(logits,labels,opens)
    lp=logits-logsumexp(logits,axis=1,keepdims=True)
    members=np.array([r['named_log_probabilities'][k] for k in NAMES])
    ranking=np.array([r['locator_rank_scores'][k] for k in NAMES])
    common=max(r['open_log_probabilities'].values())
    out=[]
    for i,k in enumerate(NAMES):
        pieces=tuple(['h','eɪ',*ctc.P['name_phones'][k]])
        phrase=ctc.P['phones'][k]
        trace=ctc.path_score(lp,labels,phrase,trace=True)
        b=np.cumsum([0,*map(len,pieces)])
        peak=[np.log(max(1.e-8,ctc.evidence_at(lp,trace,a,z))) for a,z in zip(b,b[1:])]
        own=members[i];others=np.arange(8)!=i
        full=ctc.path_score(lp,labels,phrase[:-len(pieces[-1])])
        nonhey=ctc.path_score(lp,labels,phrase[3:])
        out.append([own/len(lp),(own-common)/len(lp),(own-full)/len(lp),(own-nonhey)/len(lp),
                    ranking[i]/len(lp),(ranking[i]-ranking[others].max())/len(lp),(own-members[others].max())/len(lp),
                    min(peak[:2]),min(peak[2:]),peak[-1],np.mean(peak[2:]),int(k==r['winner'])])
    return np.nan_to_num(out,nan=-60,neginf=-60,posinf=60).clip(-60,60),(r if full else r.get('open_id'))
def frame_emissions(z,pars):
    a=(z-pars['mean'])/pars['scale']
    a=a@pars['w0']+pars['b0']
    a=(a-a.mean(axis=1,keepdims=True))/np.sqrt(a.var(axis=1,keepdims=True)+1.e-5)
    a=a*pars['ln_w']+pars['ln_b']
    a=a/(1.+np.exp(-np.clip(a,-40,40)))
    a=a@pars['w1']+pars['b1']
    a=a/(1.+np.exp(-np.clip(a,-40,40)))
    a=a@pars['w2']+pars['b2']
    return a-logsumexp(a,axis=1,keepdims=True)
def bundle(z,local,native,opens,nn,cues):
    lp=frame_emissions(z,nn)
    terms=list(WORDS)
    lex=[q for li in opens.values() for s in li if (q:=phone_model.open_sequence(s))]
    variants=[]
    for q in WORDS:
        sub=[q[2:],q[1:],q[:-1],q[:-2],q[:2]]
        sub.extend(q[:j]+q[j+1:] for j in range(2,len(q)))
        variants.append(sub);terms.extend(sub)
    terms.extend(lex);allsc=graph_scores(lp,terms);sp=word_spans(lp);sc=np.array([allsc[q] for q in WORDS])
    out=[]
    for i,(word,spans) in enumerate(zip(WORDS,sp)):
        val=sc[i];lens=np.array([len(a) for a in spans]);scaled=np.sqrt(len(lp));mask=np.arange(8)!=i
        strength=np.array([lp[a,P_INDEX[p]].mean() if len(a) else -20. for p,a in zip(word,spans)])
        option=variants[i];deletions=np.array([(val-allsc[q])/scaled for q in option])
        other=sc[mask];family=sc[:4] if i<4 else sc[4:];otherfamily=sc[4:] if i<4 else sc[:4]
        local_cues=[]
        for which,j in AXIS_POS[int(i>=4)]:
            pos=AXES[which]
            if word[j] not in pos:continue
            sign=1. if word[j]==pos[1] else -1.
            local_cues.append(sign*local_logit(segment_signature(local,spans[j]),cues[which]))
        weak=min(local_cues);avg=np.mean(local_cues)
        while len(local_cues)<3:local_cues.append(0.)
        opening=max((allsc[q] for q in lex),default=-1.e4)
        out.append(np.r_[native[i],val/len(lp),(val-other.max())/scaled,(val-otherfamily.max())/scaled,
                 (val-max(np.delete(family,i%4)))/scaled,(val-opening)/len(lp),(val-lp.max(axis=1).sum())/len(lp),
                 deletions[:5],deletions[5:].min(),strength.min(),strength[0],strength[1],strength[-1],strength[-2],
                 strength[2:].mean(),np.log1p(lens[-1]),np.log1p(lens[-2]),weak,avg,local_cues,int(i>=4)])
    return np.nan_to_num(out,nan=-60,neginf=-60,posinf=60).clip(-60,60)
