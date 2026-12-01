"""Small independent phonetic discriminants learned from prior synthetic calibrations."""
import numpy as np
import contrast
NAMES=contrast.NAMES
AXES=contrast.AXES
def mask_labels(y,k):
    if k=='open':return np.ones(len(y),bool),np.isin(y,NAMES)
    if k=='family':return np.isin(y,NAMES),np.isin(y,NAMES[4:])
    if k=='vb':return np.isin(y,NAMES[4:]),np.isin(y,('VOSEN','VOZEN'))
    if k=='sz':return np.isin(y,NAMES[4:]),np.isin(y,('VOZEN','BOSEN_Z'))
    return np.isin(y,NAMES[:4]),y=={'mn':'NERO','rm':'MEMO','ie':'MIRO'}[k]
def fit(x,y,weights=None,blend=.6,reg=.1,feature='all'):
    from sklearn.linear_model import LogisticRegression
    out={}
    for k in AXES:
        mask,positive=mask_labels(y,k)
        xx=x[k][mask]
        select=np.ones(xx.shape[1],bool)
        if feature=='native' and k not in ('family','open'):
            select[:]=False;select[0]=True
        mu=xx.mean(axis=0);sd=xx.std(axis=0).clip(.12)
        design=(xx-mu)/sd;design[:,~select]=0.
        # Strong canonical whole-name contrasts receive the same prior weight as each measured region.
        if k not in ('open','family'):
            design[:,0]*=np.sqrt(len(mu))*blend
        model=LogisticRegression(C=reg,class_weight='balanced',max_iter=300).fit(design,positive[mask],sample_weight=None if weights is None else weights[mask])
        coef=model.coef_[0].copy()
        if k not in ('open','family'):coef[0]*=np.sqrt(len(mu))*blend
        out[k]=(mu,sd,coef,model.intercept_[0])
    return out
def project(x,p):
    z={k:((x[k]-mu)/sd)@coef+b for k,(mu,sd,coef,b) in p.items()}
    comp=np.column_stack((np.zeros(len(z['mn'])),z['ie'],z['mn'],z['rm']))
    # Sibilant word classification is the cross-product of its two observed contrasts.
    sb=np.column_stack((z['vb']-z['sz'],-z['vb']-z['sz'],z['vb']+z['sz'],-z['vb']+z['sz']))*.5
    win=np.where(z['family']>0,sb.argmax(axis=1)+4,comp.argmax(axis=1))
    marg=np.where(z['family']>0,np.sort(sb,axis=1)[:,-1]-np.sort(sb,axis=1)[:,-2],
                  np.sort(comp,axis=1)[:,-1]-np.sort(comp,axis=1)[:,-2])
    return win,marg,z
