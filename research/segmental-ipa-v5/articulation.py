"""Factorized contrasts across the eight English phrase pronunciations."""
import numpy as np
from scipy.special import logsumexp
def lexical(x,pars):
    mean,scale,weight,bias=pars
    return (x-np.asarray(mean))/np.asarray(scale)@np.asarray(weight)+bias
AXES=('family','mn','ie','rm','vb','sz')
PAIR={'family':([4,5,6,7],[0,1,2,3]),'mn':([2],[0]),'ie':([1],[0]),'rm':([3],[0]),'vb':([4,6],[5,7]),'sz':([6,7],[4,5])}
def contrast_array(mat,axis):
    pos,neg=PAIR[axis]
    obj=mat[:,[0,4,5,6,9,10,12,13,14,15,23,24,29,32,33,34,35,36]]
    return obj[pos].mean(axis=0)-obj[neg].mean(axis=0)
def ranks(values):
    if values['family']>0:
        b,z=values['vb'],values['sz']
        families=np.array([b-z,-b-z,b+z,-b+z])*.5
        return 4+int(np.argmax(families)),float(np.sort(families)[-1]-np.sort(families)[-2])
    families=np.array([0,values['ie'],values['mn'],values['rm']])
    return int(np.argmax(families)),float(np.sort(families)[-1]-np.sort(families)[-2])
def combine(obs,mat,models,blend):
    base,onset,vowel=obs;values={}
    for axis in AXES:
        z=lexical(base[axis],models[axis]['local'])+blend*lexical(contrast_array(mat,axis),models[axis]['segment'])
        if axis=='ie':z+=2*lexical(vowel,models[axis]['physical'])
        if axis=='vb' and onset is not None:z+=3*lexical(onset,models[axis]['physical'])
        values[axis]=float(z)
    return values
