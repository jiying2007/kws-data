#!/usr/bin/env python3
"""Verify the ninth registered synthetic development screen against its published records.

Run alongside cross-engine-development-{method,registration,result}.json:
    python verify_development.py --evidence /path/to/extracted/first-returns

Exit 0 means the evidence agrees with the publication. With --require-pass, a
verified screen that missed its advance criteria exits 1. Invalid evidence exits 2.
The verifier runs offline, uses only the Python standard library and prints aggregates.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import wave


PUBLIC = {
    "method": "d1bdb002bc193de3c7b55d1c75ca469d707af4469f0c5187aac40a217aa3fba0",
    "registration": "127a13fce65e521d6e0998881bd7fd50920a1b57e98c30445a3275bbbf330fad",
    "result": "82d983f34806b2d19827507eddef5f9e05d87f935aca79c13f802ea92bd30910",
}
NAMES = ("MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z")
TARGETS = ("MERO", "VOSEN")
OPEN = ("OPEN_HEY", "OPEN_PLAIN", "HEY", "PARTIAL")
EXTRA = ("FOSEN_S", "FOSEN_Z", "VOSEN_NO_INITIAL", "VOSEN_NO_FINAL")
ARMS = {"previous": "earlier_two_veto_decision", "local": "local_contrast_decision",
        "with_coda": "physical_coda_decision", "primary": "research_decision"}


class InvalidEvidence(ValueError):
    pass


def require(condition, description):
    if not condition:
        raise InvalidEvidence(description)


def equal(description, first, *others):
    require(all(first == other for other in others), description)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected, description):
    data = path.read_bytes()
    equal(description, digest(data), expected)
    return data


def document(path, expected, description):
    return json.loads(checked(path, expected, description))


def indexed(rows, key="id"):
    by_key = {row[key]: row for row in rows}
    require(len(rows) == len(by_key) == 96, "missing or repeated cohort member")
    return by_key


def verify_wave(path, entry):
    data = checked(path, entry["wav_sha256"], "WAV digest")
    with wave.open(io.BytesIO(data)) as audio:
        require((audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype())
                == (16000, 1, 2, "NONE"), "canonical WAV format")
        samples = audio.getnframes()
        pcm = audio.readframes(samples)
    require(samples == entry["samples"] and len(pcm) == 2 * samples and samples >= 400, "WAV length")
    equal("canonical PCM digest", digest(pcm), entry["pcm_sha256"])
    return 1 + (samples - 400) // 320


def group_counts(rows):
    totals = Counter(row["label"] for row in rows)
    summary = {"planned": len(rows), "novel": sum(row["independent"] for row in rows),
               "own_denominators": [totals[name] for name in NAMES],
               "incoming_denominators": [len(rows) - totals[name] for name in TARGETS]}
    for arm in ARMS:
        own, incoming, origins = Counter(), Counter(), Counter()
        for row in rows:
            label = row["label"]
            prediction = row[arm] if row["independent"] else "UNKNOWN"
            if prediction == label:
                own[label] += 1
            elif prediction in TARGETS:
                incoming[prediction] += 1
                origins[f"{label} to {prediction}"] += 1
        summary[arm] = {"own_counts": [own[n] for n in NAMES],
                        "target_incoming_counts": [incoming[n] for n in TARGETS],
                        "false_target_sources": dict(origins)}
    return summary


def verify(root):
    public_dir = Path(__file__).resolve().parent
    publication = {k: document(public_dir / f"cross-engine-development-{k}.json", pin, "publication digest")
                   for k, pin in PUBLIC.items()}
    method, reg, result = (publication[k] for k in ("method", "registration", "result"))
    panel = root / "source/panel"
    shared, private, trial = panel / "shared", panel / "private", root / "trial"
    blind, native, middle = shared / "blind", shared / "observations/phoneme", shared / "middle"
    checked(shared / "source-registration.json", PUBLIC["registration"], "evidence registration")
    checked(root / "release/cross-engine-development-method.json", PUBLIC["method"], "evidence method")
    equal("registration binding", PUBLIC["registration"], method["source_registration_sha256"])
    equal("conditions and ordering", tuple(reg["conditions"]), NAMES + OPEN + EXTRA)
    equal("name order", tuple(result["names_order"]), NAMES)
    equal("target order", tuple(result["targets_order"]), TARGETS)
    equal("planned population", 96, method["requests"], reg["planned"])
    require(reg["source_calls_at_enrollment"] == reg["real_waveforms_at_enrollment"]
            == method["source_waveforms_at_method_freeze"] == 0, "pre-generation freeze")

    truth = document(shared / "authenticated-truth.json", result["truth_after_seal_sha256"], "truth seal")
    seal = document(trial / "seal.json", truth["score_seal"], "prediction seal")
    source = document(shared / "source-completion.json", truth["source"], "source receipt")
    obs = document(shared / "complete-observations.json", truth["native_observations"], "observation receipt")
    equal("registration chain", PUBLIC["registration"], truth["reg"], seal["source_registration_sha256"], source["registration"])
    equal("method chain", PUBLIC["method"], seal["method_sha256"], source["method"])
    equal("registered commit", result["registered_main"], seal["commit"], source["commit"])
    equal("source to observers and scores", truth["source"], obs["source"], seal["source_receipt"])
    equal("candidate freeze", method["immutable_model_sha256"], result["frozen_model"], seal["candidate_model"])
    equal("decision criteria freeze", method["interpretation_sha256"], seal["interpretation"])
    equal("decision criteria", document(trial / "interpretation.json", seal["interpretation"], "interpretation"),
          method["interpretation"])
    equal("operating point freeze", method["operating_point_sha256"], seal["frozen_thresholds"])
    equal("outcome-independent predictions", result["sealed_predictions"], truth["predictions"], seal["predictions"])
    require(seal["cold_reference_verified"] is True and seal["truth_released"] is False
            and source["truth_released"] is False and seal["development_only"] is True, "blind seal scope")
    require(all(x is False for x in (reg["training_authority"], reg["formal_authority"], method["training_authority"],
            method["formal_gate_authority"], result["training_authority"], result["formal_G1_run"], seal["training_authority"])),
            "development authority")

    equal("manifest chain", obs["manifest"], source["manifest"], seal["audio_manifest"])
    manifest = document(blind / "manifest.json", obs["manifest"], "audio manifest")
    equal("manifest rate", manifest["sample_rate"], 16000)
    waves = indexed(manifest["rows"])
    truth_rows = indexed(truth["rows"])
    equal("native chain", obs["native"], seal["native_seal"])
    equal("middle chain", obs["middle"], seal["middle_seal"])
    nseal = indexed(document(native / "sealed.json", obs["native"], "native seal")["rows"])
    mseal = indexed(document(middle / "sealed.json", obs["middle"], "middle seal")["rows"], "input")
    logits = document(native / "verified-logits.json", obs["verified_logits"], "verified logits")
    equal("native logits seal", logits["original_seal"], obs["native"])
    emitted = indexed(logits["rows"])
    plan = document(private / "plan.json", reg["private_plan"], "source plan")
    planned = indexed(plan["rows"])
    equal("registered parents", plan["parents"], reg["parents"])
    returns = indexed(document(private / "returns.json", source["returns"], "first-return ledger"))
    require(all(x == 96 for x in (seal["planned"], seal["n"], truth["planned"], obs["actual"],
            source["attempts"], source["succeeded"])), "registered first returns")
    require(source["source_failures"] == 0, "source nonreturns")
    previous = document(trial / "earlier.json", seal["baseline_file"], "independent baseline")
    predictions = document(trial / "predictions.json", seal["predictions"], "prediction records")
    for output, freeze in ((previous, method["baseline_model_sha256"]), (predictions, method["immutable_model_sha256"])):
        equal("scorer model", freeze, output["model_manifest_sha256"])
        equal("scorer operating point", seal["frozen_thresholds"], output["thresholds_sha256"])
        equal("scorer input", obs["manifest"], output["manifest_sha256"])
        equal("scorer middle binding", obs["middle"], output["middle_seal_sha256"])
        equal("scorer native initialization", output["observed_native_lock_sha256"], output["expected_native_initialization_sha256"])
        checked(native / "model-lock.json", output["observed_native_lock_sha256"], "native initialization")
        require(output["n"] == 96 and output["training_authority"] is False and output["formal_gate_authority"] is False,
                "scorer population and scope")
    base, scored = indexed(previous["rows"]), indexed(predictions["rows"])
    equal("cohort joins", waves.keys(), truth_rows.keys(), planned.keys(), returns.keys(), nseal.keys(),
          emitted.keys(), base.keys(), scored.keys())
    equal("middle cohort", set(mseal), {r["pcm_sha256"] for r in waves.values()})
    equal("delivered WAV population", {p.stem for p in blind.glob("*.wav")}, set(waves))
    equal("delivered 392 population", {p.stem for p in native.glob("*.f32")}, set(waves))
    equal("delivered middle population", {p.stem for p in middle.glob("*.f16")}, set(mseal))

    history_pin = method["history_pcm_sha256"]
    equal("prior archive pin", history_pin, reg["bound_files"]["history"])
    history = document(root / "dev/post-history.json", history_pin, "prior PCM ledger")
    prior = set(history)
    equal("prior population", len(prior), len(history), method["history_unique"], source["prior_pcm_count"])
    registered = {r["source_parent"]: r["engine"] for r in reg["parents"]}
    equal("family coverage", Counter(registered.values()), {"E": 2, "F": 2, "P": 2})
    population, rows, seen = Counter(), [], set()
    prior_hits = within_hits = 0
    for identifier, request in planned.items():
        require(re.fullmatch(r"[0-9a-f]{32}", identifier), "anonymous identifier format")
        meta, target, ret = waves[identifier], truth_rows[identifier], returns[identifier]
        old, new, measurement = base[identifier], scored[identifier], nseal[identifier]
        proof = emitted[identifier]
        pcm = meta["pcm_sha256"]
        require(re.fullmatch(r"[0-9a-f]{64}", pcm), "PCM digest format")
        frames = verify_wave(blind / (identifier + ".wav"), meta)
        equal("input across sources and scorers", pcm, target["pcm_sha256"], ret["pcm_sha256"],
              measurement["input"], proof["input"], old["pcm_sha256"], new["pcm_sha256"])
        equal("scorer WAV", meta["wav_sha256"], old["wav_sha256"], new["wav_sha256"])
        equal("frame geometry", frames, new["frames"], old["frames"])
        equal("native capture binding", measurement["capture"], old["native_capture_sha256"],
              new["native_capture_sha256"], proof["capture"])
        capture = document(native / (identifier + ".capture.json"), measurement["capture"], "native capture")
        equal("native capture PCM", pcm, capture["input"])
        equal("native measurements", capture["logits_sha256"], proof["logits"], old["logits_sha256"], new["logits_sha256"])
        raw = checked(native / (identifier + ".f32"), proof["logits"], "native 392 measurements")
        require(len(raw) == frames * 392 * 4 and len(capture["frame_ids"]) == frames, "native geometry")
        equal("middle measurements", mseal[pcm]["sha256"], old["middle_sha256"], new["middle_sha256"])
        raw = checked(middle / (pcm + ".f16"), mseal[pcm]["sha256"], "middle measurements")
        require(len(raw) == frames * 192 * 2, "two middle layers geometry")
        orig = private / "native"
        started = json.loads((orig / (identifier + ".started.json")).read_bytes())
        equal("single registered source invocation", started, dict(attempt=1, id=identifier, seed=request["seed"],
              registration=PUBLIC["registration"], method=PUBLIC["method"]))
        recording = json.loads((orig / (identifier + ".native.json")).read_bytes())
        source_ext = ".f32" if request["engine"] == "P" else ".s16"
        equal("native source identity", recording["id"], identifier)
        equal("native source encoding", recording["ext"], source_ext)
        equal("native source commitment", recording["sha256"], ret["native"])
        raw_source = checked(orig / (identifier + source_ext), ret["native"], "native source first-return bytes")
        require(len(raw_source) == recording["samples"] * (4 if source_ext == ".f32" else 2), "native source geometry")
        started = json.loads((native / (identifier + ".started.json")).read_bytes())
        returned = json.loads((native / (identifier + ".returned.json")).read_bytes())
        equal("single native observation", started, dict(input=pcm, attempts=1))
        require(returned.get("input") == pcm and returned.get("native_return") is True, "native observation returned")
        label, engine, parent = (request[k] for k in ("label", "engine", "source_parent"))
        equal("source labels", (label, engine, parent), (target["label"], target["engine"], target["source_parent"]))
        equal("source parent family", registered[parent], engine)
        require(label in NAMES + OPEN + EXTRA, "registered label")
        category = "named" if label in NAMES else "standard_open" if label in OPEN else "extra"
        equal("condition category", target["category"], category)
        population[parent, label] += 1
        in_prior, within = pcm in prior, pcm in seen
        require(ret["prior"] is in_prior and ret["panel"] is within and target["independent"] is (not (in_prior or within)),
                "first-return novelty")
        prior_hits += in_prior
        within_hits += within
        seen.add(pcm)
        equal("independent baseline decision", old["research_decision"], new["earlier_two_veto_decision"])
        arms = {arm: new[field] for arm, field in ARMS.items()}
        require(all(d in (*NAMES, "UNKNOWN") for d in arms.values()), "decision alphabet")
        rows.append(dict(label=label, engine=engine, category=category, independent=target["independent"], **arms))

    equal("complete parent-condition factorial", population,
          Counter((p, lab) for p in registered for lab in NAMES + OPEN + EXTRA))
    equal("prior overlap count", prior_hits, source["previous_pcm_collisions"])
    equal("within-draw overlap count", within_hits, source["within_draw_collisions"])
    equal("new waveform count", len(seen - prior), source["new_pcm_count"])
    after = document(private / "post-history.json", source["post_history"], "post-draw PCM ledger")
    equal("post-draw population", len(prior | seen), len(after), result["novel_history_after"], source["cumulative_unique"])
    equal("post-draw union", set(after), prior | seen)
    strata = {"all96": rows, "standard72": [r for r in rows if r["category"] != "extra"],
              "extra24": [r for r in rows if r["category"] == "extra"]}
    strata.update({e: [r for r in rows if r["engine"] == e] for e in "EFP"})
    groups = {k: group_counts(v) for k, v in strata.items()}
    equal("complete four-arm counts and denominators in six strata", groups, result["groups"])
    gains, losses = Counter(), Counter()
    for r in rows:
        if r["independent"] and r["label"] in NAMES and r["previous"] != r["primary"]:
            if r["previous"] == r["label"]:
                losses[r["label"]] += 1
            if r["primary"] == r["label"]:
                gains[r["label"]] += 1
    equal("named gains", gains, result["gains"])
    equal("named losses", losses, result["losses"])
    all_rows = groups["all96"]
    checks = {"all_96_novel": all_rows["novel"] == 96,
              "eight_name_coverage": all(k >= 5 and n == 6 for k, n in zip(all_rows["primary"]["own_counts"], all_rows["own_denominators"])),
              "zero_target_incoming": all(k == 0 and n == 90 for k, n in zip(all_rows["primary"]["target_incoming_counts"], all_rows["incoming_denominators"])),
              "retain_previously_correct_full_names": not losses}
    passed = all(checks.values())
    equal("advance requirements", checks, result["checks"])
    require(result["advance_to_formal"] is passed, "published decision")
    return dict(evidence_verified=True, advance_to_formal=passed, formal_G1_run=False,
                training_authority=False, checks=checks, names_order=NAMES, targets_order=TARGETS,
                gains=gains, losses=losses, groups=groups, frozen_model=seal["candidate_model"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path, help="extracted first-return evidence root")
    parser.add_argument("--require-pass", action="store_true", help="exit 1 for a verified negative screen")
    args = parser.parse_args()
    try:
        summary = verify(args.evidence)
    except InvalidEvidence as exc:
        print("Evidence invalid: " + str(exc), file=sys.stderr)
        return 2
    except (OSError, EOFError, KeyError, IndexError, TypeError, ValueError, wave.Error):
        print("Evidence invalid: a required record is missing or malformed.", file=sys.stderr)
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 1 if args.require_pass and not summary["advance_to_formal"] else 0


if __name__ == "__main__":
    sys.exit(main())
