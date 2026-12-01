"""Fit and reproduce the /i/–/ɛ/ development anchor from the two spent calibrations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_onset import DESIGNS, raw_digest
import vowel


def observed(root, expected_sha):
    path = root / "design.json"
    if raw_digest(path) != expected_sha:
        raise ValueError("development design")
    design = json.loads(path.read_bytes())
    if design["role"] != "scorer_calibration" or len(design["rows"]) != 72:
        raise ValueError("development calibration shape")
    _, labels = vowel.aligned.vocabulary(root / "weights/phoneme/vocab.json")
    controls = root / "controls/blind"
    roster = {r["id"]:r["pcm_sha256"] for r in json.loads((controls/"manifest.json").read_bytes())["rows"]}
    for row in design["rows"]:
        word = row["condition_id"]
        if word not in vowel.WORDS:
            continue
        ident = row["id"]
        with wave.open(str(controls / (ident+".wav")), "rb") as w:
            if (w.getnchannels(),w.getframerate(),w.getsampwidth()) != (1,16000,2):
                raise ValueError("development PCM geometry")
            pcm = w.readframes(w.getnframes())
        native = root / "observations/phoneme"
        capture = json.loads((native/(ident+".capture.json")).read_bytes())
        raw = (native/(ident+".f32")).read_bytes()
        if (hashlib.sha256(pcm).hexdigest() != roster[ident] or capture["input"] != roster[ident]
                or hashlib.sha256(raw).hexdigest() != capture["logits_sha256"]):
            raise ValueError("development observations")
        lg = np.frombuffer(raw,dtype="<f4").reshape(-1,len(labels))
        x = vowel.acoustic_features(np.frombuffer(pcm,dtype="<i2"), lg-logsumexp(lg,axis=1,keepdims=True), labels)
        if x is None:
            raise ValueError("missing vowel evidence in development")
        yield x, int(word=="MIRO"), (row["voice_family"], design["batch_id"], row["engine"])


def fit(x,y):
    p = y.mean()
    weight = np.where(y==1,.5/p,.5/(1-p))
    mean = np.average(x,axis=0,weights=weight)
    std = np.maximum(.001,np.sqrt(np.average((x-mean)**2,axis=0,weights=weight)))
    normal = (x-mean)/std
    w = np.linalg.solve((normal.T*weight)@normal+16*np.eye(x.shape[1]), (normal.T*weight)@(2*y-1))
    return mean,std,w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("first","second","output"):
        parser.add_argument(argument,type=Path)
    args = parser.parse_args()
    examples = [e for p,sha in zip((args.first,args.second),DESIGNS) for e in observed(p,sha)]
    x,y,groups = map(np.array,zip(*examples))
    if len(y) != 48 or sum(y) != 12:
        raise ValueError("wrong vowel training denominator")
    scores = {}
    for j,field in enumerate(("voice_family","batch","engine")):
        pred = np.zeros(len(x))
        for key in sorted(set(groups[:,j])):
            te = groups[:,j] == key
            mean,std,w = fit(x[~te],y[~te])
            pred[te] = ((x[te]-mean)/std)@w
        scores[field] = int(np.sum((pred>0)==y))
    mean,std,w = fit(x,y)
    params = {"features":vowel.FEATURES,"mean":mean.round(8).tolist(),"std":std.round(8).tolist(),
              "weights":w.round(8).tolist(),"ridge":16,"training_rows":len(y)}
    with args.output.open("x", encoding="utf8") as f:
        json.dump(params,f,sort_keys=True,indent=2); f.write("\n")
    print(json.dumps(scores,sort_keys=True))


if __name__ == "__main__":
    main()
