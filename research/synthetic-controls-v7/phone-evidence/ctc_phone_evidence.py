"""Post-hoc native XLSR CTC probabilities for anonymous controls, without model calls."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp


WORDS = {
    "M": "heɪmɛroʊ",
    "M_i": "heɪmiroʊ",
    "M_n": "heɪnɛroʊ",
    "V": "heɪvoʊsən",
    "V_b": "heɪboʊsən",
    "V_z": "heɪvoʊzən",
}
FAMILIES = {"M": ["M_i", "M_n"], "V": ["V_b", "V_z"]}


def normalize(token):
    return token.translate(
        str.maketrans({"ˈ": "", "ˌ": "", "/": "", ".": "", " ": "", "ɹ": "r"})
    )


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exact_logp(log_probs, labels, target):
    """Marginalize all CTC alignments whose collapsed normalized token string is target.

    Empty tokens are pooled into one state because a special frame resets a repeat
    of any audible ID. Aliases and alternative segmentations retain distinct IDs.
    """
    length = len(target)
    ended = [[] for _ in range(length + 1)]
    # An empty last token is possible at each offset, including offset zero.
    states = [(pos, None) for pos in range(length + 1)]
    for pos in range(length + 1):
        ended[pos].append(pos)
    silent_ids = []
    for idx, sym in enumerate(labels):
        if not sym:
            silent_ids.append(idx)
            continue
        for start in range(length):
            if target.startswith(sym, start):
                stop = start + len(sym)
                ended[stop].append(len(states))
                states.append((stop, idx))
    if not silent_ids:
        raise ValueError("no blank")
    incoming = []
    emit_ids = []
    for state, (pos, idx) in enumerate(states):
        if idx is None:
            incoming.append(ended[pos])
            emit_ids.append(len(labels))
        else:
            start = pos - len(labels[idx])
            # Repeating the previous raw ID stays at this offset. Emitting
            # it anew advances from the earlier offset and needs a different last ID.
            incoming.append([state] + [j for j in ended[start] if states[j][1] != idx])
            emit_ids.append(idx)
    n = len(states)
    preds = np.full((n, max(map(len, incoming))), n, dtype=np.intp)
    for j, neighbors in enumerate(incoming):
        preds[j, : len(neighbors)] = neighbors
    emit_ids = np.asarray(emit_ids, dtype=np.intp)
    mass = np.full(n + 1, -np.inf, dtype=np.float64)
    mass[0] = 0.0
    for frame in log_probs:
        emissions = np.append(frame, logsumexp(frame[silent_ids]))
        mass[:n] = logsumexp(mass[preds], axis=1) + emissions[emit_ids]
    return float(logsumexp(mass[ended[-1]]))


def exhaustive_tests():
    rng = np.random.default_rng(19621)
    count = 0
    for labels in [["", "a", "b"], ["", "", "a", "a", "aa"], ["", "r", "r", "er", "e"]]:
        for frames in range(1, 5):
            a = rng.normal(size=(frames, len(labels)))
            lp = a - logsumexp(a, axis=1, keepdims=True)
            brute = {}
            for path in itertools.product(range(len(labels)), repeat=frames):
                key = "".join(labels[i] for i, _ in itertools.groupby(path))
                brute[key] = brute.get(key, 0.0) + float(
                    np.exp(sum(lp[t, i] for t, i in enumerate(path)))
                )
            for target in set(brute) | {"", "aa", "z", "eer"}:
                x = np.exp(exact_logp(lp, labels, target))
                if not np.isclose(x, brute.get(target, 0.0), atol=3e-14, rtol=2e-12):
                    raise AssertionError(
                        (labels, frames, target, x, brute.get(target, 0.0))
                    )
                count += 1
    return count


def score(root, public):
    rows = read(public / "rows.json")
    seals = {
        r["id"]: r for r in read(root / "observations/phoneme/sealed.json")["rows"]
    }
    preflight = read(root / "observations/phoneme/preflight.json")
    if preflight["manifest"] != rows["blind_manifest_sha256"] or len(seals) != 24:
        raise ValueError("blind identity")
    vocab_path = root / "weights/phoneme/vocab.json"
    if (
        digest(vocab_path)
        != "d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0"
    ):
        raise ValueError("vocabulary")
    symbols = read(vocab_path)
    labels = [None] * len(symbols)
    for t, i in symbols.items():
        labels[i] = "" if i in (0, 1, 2, 3) else normalize(t)
    if len(labels) != 392 or any(x is None for x in labels):
        raise ValueError("label indexing")
    encoded = {c: normalize(s) for c, s in WORDS.items()}
    samples = []
    for row in rows["rows"]:
        clip = row["id"]
        p = root / "observations/phoneme"
        cfile = p / (clip + ".capture.json")
        lf = p / (clip + ".f32")
        cap = read(cfile)
        if (
            digest(cfile) != seals[clip]["capture"]
            or digest(cfile) != row["capture_sha256"]["phoneme"]
            or cap["input"] != row["pcm_sha256"]
            or digest(lf) != cap["logits_sha256"]
        ):
            raise ValueError("native binding")
        logits = np.fromfile(lf, dtype="<f4").astype("float64").reshape(-1, len(labels))
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite")
        lp = logits - logsumexp(logits, axis=1, keepdims=True)
        path = lp.argmax(axis=1).tolist()
        if path != cap["frame_ids"]:
            raise ValueError("native argmax")
        greedy = "".join(labels[i] for i, _ in itertools.groupby(path))
        logs = {c: exact_logp(lp, labels, s) for c, s in encoded.items()}
        union = logsumexp(list(logs.values()))
        if union > 1e-10:
            raise ValueError("disjoint target classes exceed unit mass")
        log_open = float(np.log(-np.expm1(min(0.0, union)))) if union < 0 else -np.inf
        cell = row["cell"]
        fam = cell[0]
        competition = [x for x in [fam] + FAMILIES[fam] if x != cell]
        same = logs[cell] - max(logs[x] for x in competition)
        free = exact_logp(lp, labels, greedy)
        n = len(path)
        samples.append(
            {
                "id": clip,
                "pcm_sha256": row["pcm_sha256"],
                "source_logit_sha256": cap["logits_sha256"],
                "engine": row["engine"],
                "style": row["style"],
                "cell": cell,
                "frames": n,
                "log_probability_of_six_fixed_strings": logs,
                "log_probability_of_all_other_strings": log_open,
                "log_probability_of_greedy_string": free,
                "log_probability_of_unconstrained_best_frame_path": float(
                    lp.max(axis=1).sum()
                ),
                "own_minus_best_foil_per_frame": same / n,
                "own_minus_best_other_of_six_per_frame": (
                    logs[cell] - max(v for k, v in logs.items() if k != cell)
                )
                / n,
                "own_minus_greedy_string_per_frame": (logs[cell] - free) / n,
                "own_minus_open_rest_per_frame": (logs[cell] - log_open) / n,
                "closed_rank": 1 + sum(v > logs[cell] for v in logs.values()),
                "greedy_matches_intent": greedy == encoded[cell],
            }
        )
    return samples


def aggregate(samples):
    groups = []
    for eng in ("espeakng", "kokoro"):
        for cell in WORDS:
            rr = [r for r in samples if r["engine"] == eng and r["cell"] == cell]
            d = {
                "engine": eng,
                "cell": cell,
                "n": len(rr),
                "best_known": sum(r["closed_rank"] == 1 for r in rr),
                "outweighs_all_other_strings": sum(
                    r["own_minus_open_rest_per_frame"] > 0 for r in rr
                ),
                "free_greedy_matches": sum(r["greedy_matches_intent"] for r in rr),
            }
            d["top_known_counts"] = {
                word: sum(
                    max(
                        r["log_probability_of_six_fixed_strings"],
                        key=r["log_probability_of_six_fixed_strings"].get,
                    )
                    == word
                    for r in rr
                )
                for word in WORDS
            }
            d["target_probability_range"] = [
                min(
                    math.exp(r["log_probability_of_six_fixed_strings"][cell])
                    for r in rr
                ),
                max(
                    math.exp(r["log_probability_of_six_fixed_strings"][cell])
                    for r in rr
                ),
            ]
            d["unlisted_probability_range"] = [
                min(math.exp(r["log_probability_of_all_other_strings"]) for r in rr),
                max(math.exp(r["log_probability_of_all_other_strings"]) for r in rr),
            ]
            for k in ("own_minus_best_foil_per_frame", "own_minus_open_rest_per_frame"):
                d[k] = [
                    round(min(r[k] for r in rr), 4),
                    round(max(r[k] for r in rr), 4),
                ]
            groups.append(d)
    return groups


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--self-test", action="store_true")
    a.add_argument("--private-root", type=Path)
    a.add_argument("--public", type=Path)
    a.add_argument("--output", type=Path)
    args = a.parse_args()
    tested = exhaustive_tests()
    if args.self_test:
        print("brute-force comparisons passed", tested)
        return
    if None in (args.private_root, args.public, args.output):
        a.error("private root, public directory and output required")
    samples = score(args.private_root, args.public)
    doc = {
        "scope": "post_hoc_cached_XLSR_logits_only",
        "preregistered_gate": "STAGE_A_NOT_PASSED",
        "neural_forward_calls": 0,
        "brute_force_comparisons": tested,
        "log_base": "e",
        "normalization": "same segments and token aliases as A; no stress claim",
        "open_rest": "exact complement of all six specified normalized strings under native CTC; model mass, not population prior",
        "registered_A_rows_sha256": digest(args.public / "rows.json"),
        "phoneme_observer_seal_sha256": digest(
            args.private_root / "observations/phoneme/sealed.json"
        ),
        "training_permitted": False,
        "product_promotion_permitted": False,
        "groups": aggregate(samples),
    }
    with args.output.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    for g in doc["groups"]:
        print(
            g["engine"],
            g["cell"],
            g["best_known"],
            g["outweighs_all_other_strings"],
            g["free_greedy_matches"],
            g["own_minus_best_foil_per_frame"],
            g["own_minus_open_rest_per_frame"],
        )


if __name__ == "__main__":
    main()
