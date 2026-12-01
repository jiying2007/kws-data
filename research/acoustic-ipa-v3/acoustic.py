"""Open-set whole-phrase CTC evidence with local PCM measurements of consonant contrasts."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "aligned-ipa-v2"))
import scoring as ctc
import onset
import vowel

P = json.loads((HERE / "protocol.json").read_bytes())
NAMED, OPEN = ctc.NAMED, ctc.OPEN
FIRST, SECOND = NAMED[:4], NAMED[4:]
require, file_hash, object_hash = ctc.require, ctc.file_hash, ctc.object_hash
REGISTRY = HERE / "protocol.json"


def scorer_hash():
    paths = [Path(__file__), HERE / "evaluate.py", HERE / "onset.py", HERE / "onset-parameters.json", HERE / "vowel.py", HERE / "vowel-parameters.json", REGISTRY]
    pins = {p.name: file_hash(p) for p in paths}
    pins["aligned_v2"] = ctc.scorer_hash()
    return object_hash(pins)


def spectral_cues(pcm, lp, labels):
    """Relative low/high frication power around the native union of /s/ and /z/."""
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 400)[::80]
    power = np.abs(np.fft.rfft(frames * np.hanning(400), 512))**2
    hz = np.fft.rfftfreq(512, 1 / 16000)
    high = power[:, (hz >= 3500) & (hz < 7900)].sum(axis=1)
    low = power[:, (hz >= 50) & (hz < 1000)].sum(axis=1)
    floor = max(float(power.max()) * 1e-10, 1e-14)
    union = logsumexp(lp[:, [labels.index("s"), labels.index("z")]], axis=1)
    pivot = int(union.argmax()) * 4
    region = abs(np.arange(len(high)) - pivot) <= 14
    peak = high[region].max()
    core = region & ((high + floor) >= (peak + floor) * 10**(-0.6))
    ratio = 10 * np.log10((low[core] + floor) / (high[core] + floor))
    # A medial sibilant separates both sibilant name families from all four rhotic names.
    loudness = np.mean(frames[::4]**2, axis=1)
    active = np.flatnonzero(loudness > loudness.max() * .001)
    if len(active) < 4:
        return 0., -100.
    lower = int(np.ceil(active[0] + .42 * (active[-1] - active[0])))
    return float(np.median(ratio)), float(union[lower:active[-1]+1].max())


def prepare(pcm, logits, labels, open_phones):
    """Extract cue measurements for every candidate without consulting a row identity."""
    pcm = np.asarray(pcm, dtype=np.float64)
    mat = np.asarray(logits, dtype=np.float64)
    require(mat.ndim == 2 and len(mat) > 0 and mat.shape[1] == len(labels)
            and len(pcm) >= 400 and (len(pcm)-400)//320+1 == len(mat)
            and np.isfinite(mat).all() and np.isfinite(pcm).all(), "native PCM/logit geometry")
    lp = mat-logsumexp(mat,axis=1,keepdims=True)
    context = ctc.features(mat, labels, open_phones)
    z_db, medial_peak = spectral_cues(pcm, lp, labels)
    v_score = onset.score(pcm, lp, labels)
    i_score = vowel.score(pcm, lp, labels)
    cache = {}
    def exact(phrase):
        if phrase not in cache:
            cache[phrase] = ctc.path_score(lp, labels, phrase)
        return cache[phrase]
    opens = max(context["open_log_probabilities"].values())
    rows = {}
    for key in NAMED:
        phrase = ctc.P["phones"][key]
        full = context["named_log_probabilities"][key]
        rank = context["locator_rank_scores"][key]
        spans = ctc.path_score(lp, labels, phrase, trace=True)
        pieces = ["h", "eɪ", *ctc.P["name_phones"][key]]
        points = np.cumsum([0, *map(len, pieces)])
        peaks = [ctc.evidence_at(lp, spans, a, b) for a,b in zip(points[:-1], points[1:])]
        critical = [peaks[2+int(i)] for i in ctc.P["contrasts"][key]]
        suffix = phrase[len(ctc.P["prefix"]):]
        remaining = exact(suffix)
        shortened = exact(phrase[:-len(pieces[-1])])
        frames = len(mat)
        rows[key] = {
            "whole":full/frames, "located":rank, "canonical":full,
            "open_margin":(full-opens)/frames if np.isfinite(full) and np.isfinite(opens) else (1e3 if np.isfinite(full) else -1e3),
            "prefix_gain":(rank-remaining)/frames if np.isfinite(rank) else -1e3,
            "tail_gain":(full-shortened)/frames if np.isfinite(full) else -1e3,
            "prefix_peak":min(peaks[:2]), "critical_peak":min(critical),
            "terminal_peak":peaks[-1], "name_mean":float(np.mean(peaks[2:])),
            "onset_peak":critical[0], "prefix_h":peaks[0], "prefix_vowel":peaks[1],
        }
    return {"rows":rows, "v_score":float(v_score), "i_score":float(i_score), "z_db":z_db, "medial_peak":medial_peak,
            "open_id":context["open_id"], "frames":len(mat), "signal_rms":float(np.sqrt(np.mean(pcm**2)))}


def project(record):
    """Fuse local contrasts within a family, preserving independent family competition."""
    q = P["contrast"]
    rows = record["rows"]
    located = np.array([rows[k]["located"] for k in NAMED])
    sentinel = -1e3
    if not np.isfinite(located).all():
        return {"winner":None, "open_id":record["open_id"]}
    first, second = located[:4].copy(), located[4:].copy()
    # Vocalic evidence acts only on Miro vs /ɛ/ at the same name position.
    first[1] += q["vowel_weight"] * np.clip(record["i_score"], -2., 2.)
    # Center within the family, preserving pre-fusion whole-phrase location mass.
    first += located[:4].max()-first.max()
    vb = logsumexp(second[[0,2]]) - logsumexp(second[[1,3]])
    zs = logsumexp(second[[2,3]]) - logsumexp(second[[0,1]])
    cap = q["ctc_contrast_clip"]
    clip = q["pcm_contrast_clip"]
    vb = np.clip(vb,-cap,cap) + q["v_b_weight"]*np.clip(record["v_score"],-clip,clip)
    direct_z = (record["z_db"]-q["frication_midpoint_db"])/q["frication_scale_db"]
    zs = np.clip(zs,-cap,cap) + q["s_z_weight"]*np.clip(direct_z,-clip,clip)
    second = np.array([vb-zs,-vb-zs,vb+zs,-vb+zs]) / 2
    family_adjust = q["family_medial_weight"]*np.clip(record["medial_peak"]-q["family_medial_center"],-clip,clip)
    second += located[4:].max()+family_adjust-second.max()
    scores = np.concatenate((first,second))
    best = int(scores.argmax())
    label = NAMED[best]
    win = rows[label]
    canon = [r["canonical"] for r in rows.values()]
    return {
        **{key:win[key] for key in ("whole","open_margin","name_mean","prefix_peak","critical_peak",
                                    "terminal_peak","prefix_gain","tail_gain")},
        "winner":label, "family":"rhotic" if best < 4 else "sibilant",
        "margin":float(scores[best]-np.max(np.delete(scores,best))),
        "canonical_margin":float((win["canonical"]-max(canon))/record["frames"]) if np.isfinite(win["canonical"]) else sentinel,
        "open_id":record["open_id"], "signal_rms":record["signal_rms"],
        "v_score":record["v_score"], "i_score":record["i_score"], "sibilant_low_high_db":record["z_db"],
        "medial_sibilant_log_posterior":record["medial_peak"],
        "canonical_log_mass":dict(zip(NAMED,canon)), "full_class_scores":dict(zip(NAMED,map(float,scores))),
    }


def settings():
    return [dict(margin=g,**profile) for g in P["margin_grid"] for profile in P["local_profiles"]]


def eligible(f, option):
    return bool(option is not None and f["winner"] and f["open_id"] is None
                and all(f[k] >= v for k,v in P["minimum"].items())
                and all(f[k] >= v for k,v in option.items()) and f["open_margin"] > 0)


def decide(f, lock):
    if f["winner"] and eligible(f,lock[f["family"]]):
        return f["winner"], None
    return ("OTHER",f["open_id"]) if f["open_id"] else ("UNKNOWN",None)


def fit(rows, features):
    """Reject any wrong named output. Lock both families at the same operating point."""
    require(len(rows)==len(features) and len(rows)>0,"threshold denominator")
    options = settings()
    engines = sorted({r["engine"] for r in rows})
    choices=[]
    for family in ("rhotic","sibilant"):
        valid=[]
        for t in options:
            accepts=[(r,f) for r,f in zip(rows,features,strict=True)
                     if f.get("family")==family and eligible(f,t)]
            if any(r["condition_id"] != f["winner"] for r,f in accepts):
                continue
            counts=[sum(r["engine"]==e for r,f in accepts) for e in engines]
            valid.append((t,counts))
        choices.append(valid)
    counts=dict(grid_combinations=len(options)**2,zero_false_accept_combinations=0,
                positive_worst_engine_combinations=0,best_worst_engine_named_support=0)
    best=(0,0)
    chosen=None
    for (a,x),(b,y) in itertools.product(*choices):
        totals=[l+r for l,r in zip(x,y,strict=True)]
        worst=min(totals)
        counts["zero_false_accept_combinations"]+=1
        counts["positive_worst_engine_combinations"]+=int(worst>0)
        value=(worst,sum(totals))
        if worst>0 and value>best:
            best=value
            chosen={"rhotic":a,"sibilant":b}
    counts["best_worst_engine_named_support"]=best[0]
    return chosen, counts
