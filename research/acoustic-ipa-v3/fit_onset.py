"""Rebuild the frozen /v,b/ coefficients using only the two spent calibration batches."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onset

DESIGNS = ("8be06946eb602f546b25168a9b01d778260265289327bcf26e444b46bc894cc4",
           "feb44c97b446caffa3400a179aa5212eb706df000e097b870b9012f188367492")


def raw_digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def training_batch(root, expected):
    design = root / "design.json"
    if raw_digest(design) != expected:
        raise ValueError("development registration")
    d = json.loads(design.read_bytes())
    if d["role"] != "scorer_calibration" or len(d["rows"]) != 72:
        raise ValueError("development calibration shape")
    vocab = root / "weights/phoneme/vocab.json"
    _, labels = onset.aligned.vocabulary(vocab)
    manifest = json.loads((root / "controls/blind/manifest.json").read_bytes())
    registered = {r["id"]:r["pcm_sha256"] for r in manifest["rows"]}
    features, truth, keys = [], [], []
    for row in d["rows"]:
        if row["condition_id"] not in onset.WORDS:
            continue
        ident = row["id"]
        wave_file = root / "controls/blind" / (ident + ".wav")
        with wave.open(str(wave_file), "rb") as audio:
            if (audio.getframerate(),audio.getnchannels(),audio.getsampwidth()) != (16000,1,2):
                raise ValueError("development PCM geometry")
            pcm = audio.readframes(audio.getnframes())
        cap = json.loads((root/"observations/phoneme"/(ident+".capture.json")).read_bytes())
        packet = (root/"observations/phoneme"/(ident+".f32")).read_bytes()
        if (hashlib.sha256(pcm).hexdigest() != registered[ident] or cap["input"] != registered[ident]
            or hashlib.sha256(packet).hexdigest() != cap["logits_sha256"]):
            raise ValueError("development row binding")
        logits = np.frombuffer(packet, dtype="<f4").reshape(-1,len(labels))
        value = onset.acoustic_features(np.frombuffer(pcm,dtype="<i2"), logits-logsumexp(logits,axis=1,keepdims=True), labels)
        if value is None:
            raise ValueError("missing development onset")
        features.append(value)
        truth.append(int(row["condition_id"] in ("VOSEN","VOZEN")))
        keys.append((row["voice_family"], d["batch_id"], row["engine"]))
    if len(features) != 24 or sum(truth) != 12:
        raise ValueError("development contrast roster")
    return features, truth, keys


def fit(x,y):
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0),.001)
    normalized = (x-mean) / std
    weights = np.linalg.solve(normalized.T @ normalized + 4*np.eye(x.shape[1]), normalized.T @ (2*y-1))
    return mean, std, weights


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    batch=[training_batch(p,h) for p,h in zip((args.first,args.second),DESIGNS)]
    x=np.concatenate([b[0] for b in batch]); y=np.concatenate([b[1] for b in batch])
    keys=np.concatenate([b[2] for b in batch])
    scores={}
    for index,field in enumerate(("voice_family","batch","engine")):
        predictions=np.zeros(len(x))
        for group in sorted(set(keys[:,index])):
            test=keys[:,index]==group
            mean,std,w=fit(x[~test],y[~test])
            predictions[test]=((x[test]-mean)/std) @ w
        scores[field]=int(np.sum((predictions>0)==y))
    mean,std,w=fit(x,y)
    params={"features":list(onset.FEATURES),"mean":np.round(mean,8).tolist(),"std":np.round(std,8).tolist(),
            "weights":np.round(w,8).tolist(),"ridge":4,"training_rows":len(y)}
    with args.output.open("x",encoding="utf8") as target:
        json.dump(params,target,indent=2,sort_keys=True); target.write("\n")
    print(json.dumps(scores,sort_keys=True))


if __name__=="__main__":
    main()
