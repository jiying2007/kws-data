"""Consensus between discriminative phone contrasts and an independent full-sequence CTC."""
import numpy as np
from scipy.special import logsumexp

def energies(z):
    rhotic=np.array([0,z['ie'],z['mn'],z['rm']])
    b,s=z['vb'],z['sz'];sib=np.array([b-s,-b-s,b+s,-b+s])*.5
    rhotic-=rhotic.max();sib-=sib.max()
    return np.r_[rhotic-min(18,max(z['family'],0)),sib+max(-18,min(z['family'],0))]
def measurable(mat,signals,ctc,native,names,ratio,rules,trust):
    a=energies(signals);s=np.asarray(ctc['scores']);length=ctc['frames'];den=np.sqrt(length)
    # Use per-frame normalized differences among alternatives, not absolute acoustic levels across speakers.
    rel=(s-s.max())/den
    score=a+ratio*np.clip(rel,-14,0);order=np.argsort(score);i=int(order[-1])
    primary=int(np.argmax(a));seq=int(np.argmax(s));raw=names.index(native['winner'])
    own=s[i];rival=max(np.delete(s,i))
    agrees=int(seq==i)+int(primary==i)+int(raw==i)
    xi=mat[i];margin=float(score[i]-score[order[-2]])
    seq_open=(own-ctc['open'])/den
    tail=(own-ctc['no_tail'][i])/den;hey=(own-ctc['no_hey'][i])/den
    # The native batch open lexicon is common to every utterance within that batch.
    native_open=xi[0]-native['open_max']/native['frames']
    native_any=float(np.max(mat[:,0])-native['open_max']/native['frames'])
    seq_any=(s.max()-ctc['open'])/den
    valid=not native['open_id'] and seq_open>=0
    if rules.startswith('whole'):
        # An intact member of the named set may be recognized independently of its nearest confusable name.
        valid=not native['open_id'] and native_any>=0
        if rules in ('whole_rescue','whole_confirm','whole_trigger'):
            valid=bool(not native['open_id'] and (native_any>=0 or (native_any>=-.04 and seq_any>=.5)))
        if rules=='whole_confirm':
            valid=bool(valid and agrees>=2)
        if rules=='whole_trigger' and names[i] in ('MERO','VOSEN'):
            valid=bool(valid and agrees==3)
    if rules=='registered':valid=bool(valid and native_open>=0)
    if rules=='completion':valid=bool(valid and native_open>=0 and (tail>0 or xi[20]>.5) and (hey>0 or xi[18]>.5))
    if rules=='concordant':valid=bool(valid and native_open>=0 and agrees>=2)
    if rules=='unanimous':valid=bool(valid and native_open>=0 and agrees==3)
    if trust=='contrast':
        margin-=2*max(0,a[primary]-a[i])+ratio*max(0,(s[seq]-own)/den)
    if trust=='joint':
        margin=float(min(margin,seq_open*2,max(native_open*20,0)+.5*seq_open)+(agrees-2))
    return names[i],margin,valid
