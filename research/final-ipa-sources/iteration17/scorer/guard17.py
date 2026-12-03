"""Deterministic acoustic evidence and rejection only, after the frozen R13.

No source labels, identifiers, speaker identity or external ASR transcript is
an input to these rules. All old numeric margins and eligibility stay intact.
The English CTC dynamic program consumes existing logits; it is not a forward.
"""
from functools import lru_cache
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=1)
def policy():
    return json.loads((ROOT / "POLICY.json").read_bytes())


@lru_cache(maxsize=1)
def ctc_and_labels():
    path = ROOT / "base13/core/vendor/research/synthetic-controls-v7/phone-evidence/ctc_phone_evidence.py"
    spec = importlib.util.spec_from_file_location("r17_inherited_exact_ctc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    vocab = json.loads((ROOT / "base13/joint/english-vocab.json").read_bytes())
    # The pinned English head has 51 output columns and 49 vocabulary entries.
    # Preserve the prior exact-CTC normalization: unmatched columns 49 and 50
    # remain empty, just as in the already sealed 628-row evidence.
    need(set(vocab.values()) == set(range(49)), "exact inherited 49-entry English vocabulary")
    labels = [""] * 51
    strip = str.maketrans({"ː": "", "̯": "", "͡": "", "_": ""})
    for token, index in vocab.items():
        labels[index] = "" if index == policy()["mn"]["english_blank_id"] else module.normalize(token).translate(strip)
    return module, labels


def english_pair(logits):
    import numpy as np
    from scipy.special import logsumexp
    z = np.asarray(logits, dtype=np.float64)
    need(z.ndim == 2 and z.shape[0] > 0 and z.shape[1] == 51 and np.isfinite(z).all(),
         "finite frozen English tensor with 51 columns")
    log_prob = z - logsumexp(z, axis=1, keepdims=True)
    ctc, labels = ctc_and_labels()
    config = policy()["mn"]
    m = ctc.exact_logp(log_prob, labels, config["mero_template"])
    n = ctc.exact_logp(log_prob, labels, config["nero_template"])
    need(all(math.isfinite(v) and v <= 0 for v in (m, n)), "finite complete M/N path likelihoods")
    return dict(mero_logp=m, nero_logp=n, nero_minus_mero=n-m,
                threshold=math.log(config["ratio_threshold"]))


@lru_cache(maxsize=1)
def word_lexicon():
    out = {}
    for line in (ROOT / "base13/word12/lexicon.dict").read_text().splitlines():
        token, *phones = line.split()
        need(token not in out and bool(phones), "exact inherited word12 lexicon")
        out[token] = tuple(phones)
    return out


@lru_cache(maxsize=1)
def complete_z12_labels():
    import numpy as np
    # Load the existing finite label roster only; no readout inference occurs.
    with np.load(ROOT / "base13/z12/readout.npz", allow_pickle=False) as weights:
        return tuple(str(v) for v in weights["labels"])


def finite_readout(value, labels, title):
    need(isinstance(value, (list, tuple)) and len(value) == 3 and value[0] in labels,
         "complete existing " + title + " readout")
    need(all(type(v) in (int, float) and math.isfinite(v) for v in value[1:]),
         "finite existing " + title + " scores")
    return value[0]


def measurement(row, english_logits=None):
    paths = [row["research_decision"], *row["cut_outcomes"]]
    need(len(row["cut_outcomes"]) == 2 and all(p in (*policy()["names"], "OTHER", "UNKNOWN") for p in paths),
         "recognized R13 final and conditional outcomes")
    witness = dict(mn=None, sz=None, v=None, rejects=dict(MERO=False, VOSEN=False, VOZEN=False))
    saved = row.get("r13_target_evidence")
    if "MERO" in paths:
        need(isinstance(saved, dict), "existing complete MERO target evidence")
        whole = finite_readout(saved["whisper"], complete_z12_labels(), "z12 whole-phrase")
        need(english_logits is not None, "frozen English tensor required for MERO path")
        pair = english_pair(english_logits)
        reject = pair["nero_minus_mero"] >= pair["threshold"] and whole == policy()["mn"]["required_complete_z12_label"]
        witness["mn"] = dict(**pair, complete_z12_readout=list(saved["whisper"]), rejects_mero=reject)
        witness["rejects"]["MERO"] = reject
    if "VOSEN" in paths:
        need(isinstance(saved, dict), "existing complete VOSEN target evidence")
        local = saved["phones"]["fricative"]
        local_name = finite_readout(local, ("s", "z", "deleted"), "local fricative")
        phrase = saved["phrase"]
        token = None
        lex = word_lexicon()
        if isinstance(phrase, str):
            words = phrase.split()
            if len(words) == 2 and words[0] == "hey" and phrase == " ".join(words) and words[1] in lex:
                token = words[1]
        phones = list(lex.get(token, ()))
        reject = local_name == "z" and "Z" in phones
        witness["sz"] = dict(local_readout=list(local), complete_hmm_path=phrase,
            complete_hmm_phones=phones, rejects_vosen=reject)
        witness["rejects"]["VOSEN"] = reject
    if "VOZEN" in paths:
        config = policy()["v_family"]
        values = {key: row[key] for key in ("vosen_adverse_score", "vosen_adverse_cut", "local_onset_adverse_score", "local_onset_cut")}
        need(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), "finite inherited V-family measurements")
        need(values["vosen_adverse_cut"] == config["full_form_cut"]
             and values["local_onset_cut"] == config["local_onset_cut"], "unchanged inherited V-family cuts")
        full = values["vosen_adverse_score"] > values["vosen_adverse_cut"]
        onset = values["local_onset_adverse_score"] > values["local_onset_cut"]
        witness["v"] = dict(**values, full_form_rejects_vozen=full, local_onset_rejects_vozen=onset)
        witness["rejects"]["VOZEN"] = full or onset
    return witness


def reasons(prior, witness):
    if not witness["rejects"].get(prior, False):
        return []
    if prior == "MERO":
        return ["English_complete_N_over_M_at_least_ln2_AND_z12_NERO"]
    if prior == "VOSEN":
        return ["local_z_AND_complete_word12_Z_path"]
    out = []
    if witness["v"]["full_form_rejects_vozen"]:
        out.append("inherited_full_form_gate_extended_to_VOZEN")
    if witness["v"]["local_onset_rejects_vozen"]:
        out.append("inherited_local_onset_gate_extended_to_VOZEN")
    return out


def decide(prior, witness):
    return "UNKNOWN" if witness["rejects"].get(prior, False) else prior


def apply(row, witness):
    need("r17" not in row, "do not reapply an R17 augmentation as R13 input")
    out = dict(row)
    out["research_decision"] = decide(row["research_decision"], witness)
    out["decision"] = out["research_decision"]
    out["cut_outcomes"] = [decide(d, witness) for d in row["cut_outcomes"]]
    out["r17"] = dict(witness, upstream_r13_decision=row["research_decision"],
        upstream_r13_cut_outcomes=list(row["cut_outcomes"]),
        original_decision_rejection_reasons=reasons(row["research_decision"], witness))
    return out


def verdict(row, cuts):
    winner = row["winner"]
    if winner is None or row["open_id"] is not None:
        expected = "OTHER" if row["open_id"] is not None else "UNKNOWN"
        need(row["cut_outcomes"] == [expected, expected], "fixed open/unknown path")
        return expected
    need(winner in policy()["names"] and type(row["eligible"]) is bool
         and type(row["margin"]) in (int, float) and math.isfinite(row["margin"]), "valid unchanged winner eligibility and margin")
    return row["cut_outcomes"][int(row["eligible"] and row["margin"] >= cuts[winner])]
