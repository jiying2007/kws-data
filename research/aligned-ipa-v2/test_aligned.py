"""Model-free negative controls and exact enumeration against the CTC implementation."""
import itertools
import unittest
from unittest.mock import patch
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import logsumexp

import evaluate as ev
import scoring as s

OPEN = {"HEY":["heɪ"], "OPEN_PLAIN":["kæt"], "OPEN_HEY":["heɪkæt"], "PARTIAL":["heɪmɛ","heɪvoʊ"]}
LABELS = tuple([""] + sorted(set("".join(s.P["phones"].values()) + "kætf")))


def scores(word):
    ids = [LABELS.index(char) for char in word for _ in range(2)]
    mat = np.full((len(ids),len(LABELS)), -15.)
    mat[np.arange(len(ids)),ids] = 15.
    return s.features(mat, LABELS, OPEN)


class Alignment(unittest.TestCase):
    def test_matches_all_paths_sum_and_best_alignment(self):
        rng = np.random.default_rng(4262)
        symbols = ("","","a","a","aa","b")
        for length in range(1,5):
            logits = rng.normal(size=(length,len(symbols)))
            lp = logits-logsumexp(logits,axis=1,keepdims=True)
            grouped = {}
            for ids in itertools.product(range(len(symbols)),repeat=length):
                text = "".join(symbols[k] for k,_ in itertools.groupby(ids))
                val = float(sum(lp[i,k] for i,k in enumerate(ids)))
                grouped.setdefault(text,[]).append((val,ids))
            for text,paths in grouped.items():
                exact = s.path_score(lp,symbols,text)
                self.assertAlmostEqual(exact,float(logsumexp([v for v,_ in paths])),places=11)
                selected = s.path_score(lp,symbols,text,trace=True)
                obs = [(t,k) for a,b,t,k in selected]
                oracle = [(t,k) for t,k in enumerate(max(paths)[1]) if symbols[k]]
                self.assertEqual(obs,oracle)

    def test_named_and_abstention(self):
        for name,text in s.P["phones"].items():
            feat = scores(text)
            self.assertEqual(s.decide(feat,s.grid()[0]),(name,None))
            self.assertGreater(feat["name_last_frame"],feat["name_first_frame"])
        for phrase in ["mɛroʊ","eɪmɛroʊ","feɪmɛroʊ","heɪm","kkkk"]:
            feat = scores(phrase)
            self.assertTrue(all(s.decide(feat,t)[0]=="UNKNOWN" for t in s.grid()))
        for role,forms in OPEN.items():
            for text in forms:
                self.assertEqual(s.decide(scores(text),s.grid()[0]),("OTHER",role))

    def test_all_blank_no_local_evidence(self):
        mat=np.full((20,len(LABELS)),-15.);mat[:,0]=15.
        feat=s.features(mat,LABELS,OPEN)
        self.assertTrue(all(s.decide(feat,t)[0]=="UNKNOWN" for t in s.grid()))

    def test_fresh_registration_and_fail_closed_blind(self):
        reg_keys = {"worker_sha256":s.object_hash(ev.frozen.expected_worker()), "scorer_sha256":s.scorer_hash(),
                    "protocol_sha256":s.file_hash(s.REGISTRY)}
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            for used in ("1"*64,ev.OLD_CAL):
                reg={**reg_keys,"preregistered":{"scorer_calibration":{"design_sha256":used,"batch_id":"cal"},
                     "scorer_blind":{"design_sha256":"2"*64,"batch_id":"blind"}}}
                rp=home/used
                ev.write(rp,reg)
                args=["--source-registration",str(rp),"--source-registration-sha256",s.file_hash(rp),
                      "--run",str(home),"--design",str(home/"unavailable"),"--design-sha256","2"*64,
                      "--output",str(home/"out"),"--development-manifest",str(home/"spent")]
                with patch.object(ev,"development_exclusions",return_value=set()), patch.object(
                        ev,"verify_native",side_effect=AssertionError("opened held-out audio")):
                    with self.assertRaisesRegex(ValueError,"new calibration|frozen calibration"):
                        ev.main(args)

    def test_preexisting_blind_per_class_gate_unchanged(self):
        ids=["x","y"]
        cats=[*s.NAMED,*s.OPEN]
        design={"role":"scorer_blind","rows":[{"engine":e} for e in ids for _ in range(6) for c in cats]}
        rows=[{"condition_id":c,"acoustic_id":c if c in s.NAMED else "UNKNOWN"} for e in ids for _ in range(6) for c in cats]
        evd={"rows":rows, "role":"scorer_blind","batch_id":"fixture","protocol_sha256":"x","scorer_sha256":"y","thresholds_sha256":"z"}
        self.assertTrue(ev.frozen.gates(design,evd,"a")["passed"])
        rows[-1]["acoustic_id"]="VOSEN"
        self.assertFalse(ev.frozen.gates(design,evd,"a")["passed"])


if __name__ == "__main__":
    unittest.main()
