"""Independent local /i/ versus /ɛ/ cue for the four Mero-family forms."""
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from onset import aligned

HERE = Path(__file__).resolve().parent
WORDS = ("MERO", "MIRO", "NERO", "MEMO")
BANDS = (100,350,600,900,1300,1700,2150,2700,3300,4000,5500)
POSITION = ("vowel", "vowel_minus_onset", "vowel_minus_next", "later_minus_earlier")
FEATURES = [f"{position}_{lo}_{hi}" for position in POSITION for lo,hi in zip(BANDS,BANDS[1:])]
FEATURES += ["local_i_minus_epsilon", "phrase_miro_minus_mero"]


def acoustic_features(pcm, lp, labels):
    if len(lp) < 2 or len(pcm) < 400 or not np.any(pcm):
        return None
    cues = []
    start = len(aligned.P["prefix"])
    for word in WORDS:
        spans = aligned.path_score(lp, labels, aligned.P["phones"][word], trace=True)
        times = [[t for a,b,t,_ in spans if a <= k < b] for k in (start,start+1,start+2)]
        if all(times):
            cues.append([np.median(ts) for ts in times])
    if not cues:
        return None
    onset, vowel, following = .0125 + .020*np.median(cues,axis=0)
    x = np.asarray(pcm, dtype=np.float64)
    x = x / np.max(abs(x))
    pos = np.arange(0,len(x),64)
    ix = pos[:,None] + np.arange(-200,200)
    frames = np.where((ix >= 0) & (ix < len(x)), x[np.clip(ix,0,len(x)-1)], 0)
    spec = abs(np.fft.rfft(frames*np.hamming(400), n=1024))**2
    hz = np.fft.rfftfreq(1024,1/16000)
    bands = np.column_stack([spec[:,(hz>=a)&(hz<b)].sum(axis=1) for a,b in zip(BANDS,BANDS[1:])])
    bands = np.log(np.maximum(bands,1e-10))
    bands -= bands.mean(axis=1,keepdims=True)
    time = pos/16000
    timeslices = [abs(time-t) <= .032 for t in (onset, vowel, following)]
    timeslices += [(time>=vowel-.050)&(time<=vowel),(time>=vowel)&(time<=vowel+.050)]
    if not all(np.any(mask) for mask in timeslices):
        return None
    initial, current, next_phone, early, late = [np.median(bands[mask],axis=0) for mask in timeslices]
    native_region = abs(.0125+.020*np.arange(len(lp))-vowel) < .06
    # The canonical encoding already maps tense /i:/ to /i/. Sum all matching
    # raw vocabulary IDs in the observed local frames before taking their ratio.
    local = [logsumexp(lp[np.ix_(native_region,np.asarray(labels)==v)]) for v in ("i","ɛ")]
    phrase = [aligned.path_score(lp, labels, aligned.P["phones"][w]) for w in ("MIRO","MERO")]
    if not np.isfinite(phrase).all():
        return None
    contrast = np.clip([local[0]-local[1], phrase[0]-phrase[1]],-30,30)
    return np.concatenate((current, current-initial, current-next_phone, late-early, contrast))


def score(pcm, lp, labels):
    """Positive scores favor /i/ (Miro), while negative scores favor /ɛ/."""
    value = acoustic_features(pcm, lp, labels)
    if value is None:
        return 0.
    params = json.loads((HERE/"vowel-parameters.json").read_bytes())
    if params["features"] != FEATURES:
        raise ValueError("vowel feature order")
    return float(((value-params["mean"])/params["std"]) @ params["weights"])
