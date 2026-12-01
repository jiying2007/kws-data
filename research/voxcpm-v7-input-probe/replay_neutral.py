"""Perform offline integrity replay of the restricted one-call neutral acquisition."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "automation"))
import voxcpm_native_journal as journal


def replay(root, pinned_summary):
    summary = json.loads(pinned_summary.read_bytes())
    detail = journal.pinned(root / "WITNESS.json", summary["private_witness_sha256"])
    plan = journal.pinned(root / "technical-plan.json", detail["prerendered_token_plan_sha256"])
    expected = {**plan, "reference_wav_sha256": detail["reference"]["wav_sha256"]}
    encode = journal.original_encoder(root / "tokenizer")
    wav = journal.regular(root / "mother.wav")
    native = journal.verify_mother(expected, detail["runtime"], encode, journal.regular(root / "reference.wav"),
                                   journal.regular(root / "stderr"), wav)
    journal.need(native == detail["native_witness"], "anchored neutral mother witness")
    for name in journal.SPEEDS:
        pcm = journal.postprocess(wav, name, None, shutil.which("ffmpeg"), detail["runtime"]["ffmpeg_sha256"])
        rate, retained = journal.pcm16(journal.regular(root / (name + ".wav")))
        journal.need(rate == 16000 and pcm == retained and detail["derived"][name] == {
            "samples": len(pcm) // 2, "pcm_sha256": journal.sha(pcm), "active_samples": journal.active_span(pcm)
        }, "retained neutral PCM replay")
    counts = [detail["derived"][n]["samples"] for n in ("slow", "normal", "fast")]
    journal.need(counts[0] > counts[1] > counts[2], "postprocessed speed direction")
    return {"native_returns": 1, "offline_speed_replays": 3, "samples": counts, "new_model_calls": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.evidence, HERE / "neutral-acquisition.json"), sort_keys=True))
