"""Convert each automatically aligned interior representation into two fixed corroboration bits."""
import numpy as np
def normalize(x):
    x=x.reshape(len(x),-1)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-6)
def kernel(x,ref):
    sim=np.clip(normalize(x)@ref.T,-1,1)
    return np.exp(3.*(sim-1.))+.55*sim
def infer(x,weights,graph):
    allowed={name:np.ones(len(x),bool) for name in ('MERO','VOSEN')}
    for layer in (0,1):
        g='l'+str(layer)+'_family'
        global_K=kernel(x[:,:10,layer],weights[g+'_ref'])
        family=np.argmax(global_K@weights[g+'_coefs'],axis=1)
        for label,idx in [('MERO','M_GROUP'),('VOSEN','V_GROUP')]:
            allowed[label]&=family==graph['families'].index(idx)
        for j,ref in enumerate(graph['axes']):
            key='l'+str(layer)+'_a'+str(j)
            local_K=kernel(x[:,10+4*j:14+4*j,layer],weights[key+'_ref'])
            joint=.82*local_K+.18*global_K[:,weights[key+'_idx']]
            choice=np.argmax(joint@weights[key+'_coefs'],axis=1)
            for name in allowed:
                if name in ref['encoding']:
                    allowed[name]&=choice==ref['labels'].index(ref['encoding'][name])
    return allowed
