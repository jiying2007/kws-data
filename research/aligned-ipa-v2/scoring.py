"""Segment evidence for the two candidate-relative, synthetic research tracks."""
import functools
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
AUTOMATION = HERE.parents[1] / "automation"
sys.path.insert(0, str(AUTOMATION))
import final_ipa_score as original

REGISTRY = HERE / "protocol.json"
P = json.loads(REGISTRY.read_bytes())
NAMED = tuple(P["phones"])
OPEN = original.OPEN
TARGETS = original.TARGETS
file_hash, object_hash, require = original.file_hash, original.object_hash, original.require


def scorer_hash():
    paths = [REGISTRY, Path(__file__), HERE / "evaluate.py",
             AUTOMATION / "final_ipa_score.py", AUTOMATION / "final_ipa_evaluate.py",
             original.EXACT_CTC]
    return object_hash({p.name: file_hash(p) for p in paths})


def normalize(label):
    value = original.normalized(label)
    for left, right in P["encoding_equivalences"].items():
        value = value.replace(left, right)
    return value


def vocabulary(path):
    tokens, labels = original.vocabulary(path)
    return tokens, tuple(normalize(t) for t in labels)


@functools.lru_cache(maxsize=512)
def graph(labels, target):
    """States represent (collapsed Unicode offset, final nonblank ID or silence)."""
    states = [(i, -1) for i in range(len(target) + 1)]
    at = [[i] for i in range(len(states))]
    silent = []
    for token, symbol in enumerate(labels):
        if not symbol:
            silent.append(token)
            continue
        for start in range(len(target)):
            if target.startswith(symbol, start):
                end = start + len(symbol)
                at[end].append(len(states))
                states.append((end, token))
    pred = []
    emits = []
    for index, (end, token) in enumerate(states):
        if token < 0:
            pred.append(at[end])
            emits.append(len(labels))
        else:
            start = end - len(labels[token])
            pred.append([index] + [j for j in at[start] if states[j][1] != token])
            emits.append(token)
    width = max(map(len, pred))
    predecessors = np.full((len(states), width), len(states), dtype=np.int32)
    for index, incoming in enumerate(pred):
        predecessors[index, :len(incoming)] = incoming
    return states, np.asarray(emits), predecessors, np.asarray(at[-1]), silent


def path_score(lp, labels, target, trace=False):
    states, emits, pred, ends, silent = graph(labels, target)
    silence = lp[:, silent].max(axis=1) if trace else logsumexp(lp[:, silent], axis=1)
    emit = np.column_stack((lp, silence))[:, emits]
    mass = np.full(len(states) + 1, -np.inf)
    mass[0] = 0
    if trace:
        parents = np.empty((len(lp), len(states)), dtype=np.int32)
        indexes = np.arange(len(states))
    for frame, values in enumerate(emit):
        prev = mass[pred]
        if trace:
            choice = np.argmax(prev, axis=1)
            parents[frame] = pred[indexes, choice]
            mass[:-1] = prev[indexes, choice] + values
        else:
            mass[:-1] = np.logaddexp.reduce(prev, axis=1) + values
    if not trace:
        return float(logsumexp(mass[ends]))
    state = ends[np.argmax(mass[ends])]
    if not np.isfinite(mass[state]):
        return []
    spans = []
    for frame in reversed(range(len(lp))):
        end, tok = states[state]
        if tok >= 0:
            spans.append((end - len(labels[tok]), end, frame, tok))
        state = parents[frame, state]
    return spans[::-1]


def evidence_at(lp, spans, start, end):
    rows = [float(np.exp(lp[t, k])) for a, b, t, k in spans if a < end and b > start]
    return max(rows, default=0.0)


def features(logits, labels, open_phones):
    logits = np.asarray(logits, dtype=np.float64)
    require(logits.ndim == 2 and logits.shape[0] and logits.shape[1] == len(labels)
            and np.isfinite(logits).all(), "nonfinite or malformed native acoustic evidence")
    require(all(normalize(p) for vv in open_phones.values() for p in vv), "empty open label")
    labels = tuple(labels)
    lp = logits - logsumexp(logits, axis=1, keepdims=True)
    n = len(lp)
    cache = {}
    def score(text):
        if text not in cache:
            cache[text] = path_score(lp, labels, text)
        return cache[text]
    word = {k: normalize(v) for k, v in P["phones"].items()}
    registered = {v: k for k, v in word.items()}
    require(len(registered) == len(word), "named pronunciations overlap")
    open_scores = {}
    for k, variants in open_phones.items():
        strings = set(map(normalize, variants))
        require(all(registered.setdefault(v, k) == k for v in strings), "open/named pronunciations overlap")
        open_scores[k] = float(logsumexp([score(v) for v in sorted(strings)]))
    named = {k: score(v) for k, v in word.items()}
    prefix_len = len(P["prefix"])
    def located(phrase):
        # The vowel-only path locates the onset. It never enters canonical class mass.
        suffix = phrase[prefix_len:]
        return float(logsumexp([score(cue + suffix) for cue in P["boundary_cues"]]))
    name_rank = {key: located(phrase) for key, phrase in word.items()}
    best = max(name_rank, key=name_rank.get)
    phrase = word[best]
    s = named[best]
    union = float(logsumexp(list(named.values())))
    require(union <= 1e-9, "named CTC masses overlap")
    other_mass = -math.expm1(min(0.0, union))
    free = "".join(labels[k] for k, _ in itertools.groupby(lp.argmax(axis=1)))
    open_id = registered.get(free)
    greedy_ids = lp.argmax(axis=1)
    audible = [float(np.exp(lp[t,i])) for t,i in enumerate(greedy_ids) if labels[i]]
    if open_id in NAMED or not audible or np.mean(audible) < P["min_open_greedy_posterior"]:
        open_id = None
    name = phrase[prefix_len:]
    spans = path_score(lp, labels, phrase, trace=True)
    phones = P["name_phones"][best]
    key = []
    local = []
    contrast = []
    cursor = prefix_len
    for pos, sym in enumerate(phones):
        end = cursor + len(sym)
        raw = evidence_at(lp, spans, cursor, end)
        local.append(raw)
        if str(pos) in P["contrasts"][best]:
            alt = P["contrasts"][best][str(pos)]
            rival = phrase[:cursor] + alt + phrase[end:]
            key.append(raw)
            contrast.append(name_rank[best] - located(rival) if math.isfinite(name_rank[best]) else -math.inf)
        cursor = end
    require(cursor == len(phrase) and bool(key), "registered phone segmentation")
    prefix = min(evidence_at(lp, spans, 0, 1), evidence_at(lp, spans, 1, prefix_len))
    first = [t for a,b,t,k in spans if b > prefix_len]
    def margin(rival):
        return (s - rival) / n if math.isfinite(s) else -math.inf
    return {"winner": best, "frames": n, "whole": s/n,
            "margin": (name_rank[best] - max(v for k,v in name_rank.items() if k != best))/n
            if math.isfinite(name_rank[best]) else -math.inf,
            "log_odds": name_rank[best] - max(v for k,v in name_rank.items() if k != best)
            if math.isfinite(name_rank[best]) else -math.inf,
            "canonical_margin": margin(max(v for k,v in named.items() if k != best)),
            "open_margin": margin(max(open_scores.values())), "prefix_gain": (name_rank[best] - score(name))/n if math.isfinite(name_rank[best]) else -math.inf,
            "prefix_peak": prefix, "critical_peak": min(key), "critical_gain": min(contrast)/n,
            "name_peak_mean": float(np.mean(local)), "name_first_frame": min(first, default=None),
            "name_last_frame": max(first, default=None), "unlisted_mass": other_mass,
            "named_log_probabilities": named, "locator_rank_scores": name_rank, "open_log_probabilities": open_scores,
            "open_id": open_id, "free_segments": free}


def grid():
    varying = P["grid"]
    return [dict(P["floors"], **dict(zip(varying, params))) for params in itertools.product(*varying.values())]


def decide(f, thresholds):
    named = all(f[k] >= v for k, v in thresholds.items())
    if named and f["open_id"] is None:
        return f["winner"], None
    if not named and f["open_id"] is not None:
        return "OTHER", f["open_id"]
    return "UNKNOWN", None


def fit(design, ff):
    rows = design["rows"]
    require(len(rows) == len(ff) == 72, "calibration denominator")
    engines = sorted({r["engine"] for r in rows})
    require(len(engines) == 2, "calibration engines")
    best, worst = None, 0
    counts = dict(grid_combinations=0, zero_false_accept_combinations=0,
                  positive_worst_engine_combinations=0, best_worst_engine_named_support=0)
    for thresholds in grid():
        counts["grid_combinations"] += 1
        successes = dict.fromkeys(engines, 0)
        for r, f in zip(rows, ff, strict=True):
            pred, _ = decide(f, thresholds)
            if pred in NAMED:
                if pred != r["condition_id"]:
                    break
                successes[r["engine"]] += 1
        else:
            counts["zero_false_accept_combinations"] += 1
            lowest = min(successes.values())
            counts["positive_worst_engine_combinations"] += int(lowest > 0)
            if lowest > worst:
                worst, best = lowest, thresholds
    counts["best_worst_engine_named_support"] = worst
    return best, counts
