"""Acoustic ablations, joint thresholding, and an independent native initialization mutation."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate as ev
import acoustic as s

WORDS=tuple(s.NAMED)
OPEN={"OPEN_HEY":["heɪkæt"],"OPEN_PLAIN":["kæt"],"HEY":["heɪ"],"PARTIAL":["heɪmɛr","heɪvoʊs"]}
LABELS=("",*sorted(set("".join(s.ctc.P["phones"].values())+"kætf")))
LOCK={"rhotic":s.settings()[-1],"sibilant":s.settings()[-1]}


def signal(phrase):
    sequence=[""]
    for token in phrase:
        sequence.extend((token,token,""))
    lg=np.full((len(sequence),len(LABELS)),-16.)
    lg[np.arange(len(lg)),[LABELS.index(k) for k in sequence]]=16.
    t=np.arange(400+320*(len(lg)-1))/16000
    wave=.1*np.sin(2*np.pi*175*t)
    return wave,lg


class Acoustic(unittest.TestCase):
    def test_all_eight_strong_canonical_and_concordant_pcm_cues(self):
        for key in WORDS:
            x,lg=signal(s.ctc.P["phones"][key])
            base=s.prepare(x,lg,LABELS,OPEN)
            # Isolate fusion and decision with matching measured-cue signs.
            base.update(v_score=1. if key in ("VOSEN","VOZEN") else -1.,
                        i_score=1. if key=="MIRO" else -1.,
                        z_db=10. if key in ("VOZEN","BOSEN_Z") else -20.)
            self.assertEqual(s.decide(s.project(base),LOCK),(key,None))

    def test_missing_prefix_tail_unregistered_open_and_silence(self):
        for text in ("mɛroʊ","eɪmɛroʊ","feɪmɛroʊ","heɪv","heɪvoʊs","heɪmɛr","heɪkæt","kæt","heɪ"):
            pcm,lg=signal(text)
            f=s.project(s.prepare(pcm,lg,LABELS,OPEN))
            for opt in s.settings():
                self.assertNotIn(s.decide(f,dict(rhotic=opt,sibilant=opt))[0],WORDS)
        pcm,lg=signal("heɪmɛroʊ")
        f=s.project(s.prepare(pcm*0,lg,LABELS,OPEN))
        self.assertEqual(s.decide(f,LOCK)[0],"UNKNOWN")

    def test_known_open_identity_and_open_specificity(self):
        for kind,forms in OPEN.items():
            x,lg=signal(forms[0])
            f=s.project(s.prepare(x,lg,LABELS,OPEN))
            self.assertEqual(s.decide(f,LOCK),("OTHER",kind))

    def test_joint_threshold_rejects_errors_on_either_engine(self):
        def feature(key,gap):
            return dict(s.P["minimum"],winner=key,family="rhotic" if key in s.FIRST else "sibilant",
                        margin=gap,open_id=None,open_margin=.4,critical_peak=.1,prefix_gain=.1,tail_gain=.1)
        rows=[{"engine":"a","condition_id":"MERO"},{"engine":"b","condition_id":"VOZEN"},
              {"engine":"a","condition_id":"OPEN_PLAIN"}]
        f=[feature("MERO",10),feature("VOZEN",8),feature("MIRO",3)]
        lock,counts=s.fit(rows,f)
        self.assertIsNotNone(lock)
        self.assertEqual([s.decide(x,lock)[0] for x in f],["MERO","VOZEN","UNKNOWN"])
        self.assertEqual(counts["best_worst_engine_named_support"],1)
        rows[0]["condition_id"]="OPEN_HEY"
        self.assertIsNone(s.fit(rows,f)[0])

    def test_native_initialization_bytes_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);m=base/"observations/qwen/model-lock.json";m.parent.mkdir(parents=True)
            m.write_bytes(b'{"model":1}')
            expected=hashlib.sha256(m.read_bytes()).hexdigest()
            with patch.dict(s.P,native_initialization_sha256={"qwen":expected}):
                ev.verify_initialization(base)
                m.write_bytes(b'{"model":2}')
                with self.assertRaisesRegex(ValueError,"initialization"):
                    ev.verify_initialization(base)


if __name__=="__main__":
    unittest.main()
