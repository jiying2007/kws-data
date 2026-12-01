"""Production release boundary around the immutable, replayable G1 evaluator."""
import argparse
from pathlib import Path
import tempfile

import voxcpm_native_journal as acquisition

import final_ipa_evaluate as evaluator
import final_ipa_score as score


SOURCES = score.HERE.parent / "research/final-ipa-sources/registration.json"
SOURCES_SHA = "260f0dc1656fc333a5d99cd85ab05752900f280e033dd97acc44f3b7f4efa88a"
STOPPED_CALIBRATION = "8be06946eb602f546b25168a9b01d778260265289327bcf26e444b46bc894cc4"


def role_for_design(registration, pin):
    matches = [role for role, record in registration["preregistered"].items()
               if record["design_sha256"] == pin]
    score.require(len(matches) == 1 and matches[0] in score.P["roles"], "unregistered or ambiguous study role")
    return matches[0]


def calibration_lock(root, calibration_pin, lock_path, trusted_lock_sha):
    score.require(root and lock_path and trusted_lock_sha, "sealed calibration and registered threshold lock required")
    lock = evaluator.read(lock_path)
    score.require(score.object_hash(lock) == trusted_lock_sha, "calibration lock hash")
    d, pcm, _, features = evaluator.read_native(root, root / "design.json", calibration_pin)
    score.require(d["role"] == "scorer_calibration", "calibration role binding")
    thresholds, _ = score.fit_grid(d, features)
    score.require(thresholds is not None, "calibration failed: no zero-error positive-coverage point")
    expected = {"schema": "kws-final-ipa-thresholds-v1", "protocol_sha256": score.file_hash(score.REGISTRY),
                "scorer_sha256": score.scorer_hash(), "thresholds": thresholds,
                "calibration_design_sha256": calibration_pin, "batch_id": d["batch_id"],
                "engines": sorted({r["engine"] for r in d["rows"]}),
                "families": sorted({r["voice_family"] for r in d["rows"]}),
                "pcm": sorted(pcm.values()), "ids": sorted(pcm)}
    score.require(score.object_hash(expected) == trusted_lock_sha, "thresholds differ from sealed calibration")
    return expected


def verify_blind_pass(path, trusted_hash, registered, lock_sha):
    score.require(path and trusted_hash, "prior independently anchored G1 blind pass required")
    gate = evaluator.read(path)
    blind = registered["preregistered"]["scorer_blind"]
    score.require(score.object_hash(gate) == trusted_hash and gate.get("role") == "scorer_blind"
                  and gate.get("schema") == "kws-final-ipa-gate-v1" and gate.get("passed") is True
                  and gate.get("batch_id") == blind["batch_id"] and gate.get("design_sha256") == blind["design_sha256"]
                  and gate.get("scorer_sha256") == registered["scorer_sha256"]
                  and gate.get("protocol_sha256") == registered["protocol_sha256"]
                  and gate.get("thresholds_sha256") == lock_sha and gate.get("planned_rows") == 144
                  and gate.get("receipt_count") == 576, "unverified G1 blind gate")
    counts = gate["counts"]
    own, by_engine = counts["own_supported"], counts["by_engine"]
    score.require(set(own) == set(score.NAMED) and len(by_engine) == 2 and all(set(engine) == set(own)
                  for engine in by_engine.values()) and set(counts["target_false_accepts"]) == set(score.TARGETS)
                  and all(type(value) is int and value == 0 for value in counts["target_false_accepts"].values()),
                  "incomplete G1 blind counts")
    for word in own:
        parts = [engine[word] for engine in by_engine.values()]
        score.require(all(type(n) is int and 4 <= n <= 6 for n in parts) and
                      type(own[word]) is int and sum(parts) == own[word] >= 10, "G1 blind coverage failed")


def require_voxcpm_native_journal(journal):
    if journal is None:
        raise ValueError("VoxCPM requires a registered same-call acquisition journal")
    score.require(journal.is_dir(), "unsupported VoxCPM native journal: expected a private sealed directory")


def release_acquisition(forwarded, output, design, observed_pcm, binding, native_root=None):
    # The frozen evaluator writes its original schemas into a fresh staging tree.
    # Make only the augmented evidence and its recomputed gate visible to consumers.
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        stage = Path(td) / "evaluation"
        status = evaluator.main([*forwarded, "--output", str(stage)])
        path = stage / "FINAL_IPA_EVIDENCE.json"
        evidence = evaluator.read(path)
        score.require(evidence["role"] == binding["role"] and evidence["batch_id"] == binding["batch_id"] and
                      {r["id"]: r["pcm_sha256"] for r in evidence["rows"]} == observed_pcm,
                      "native acquisition and scored inputs differ")
        if design["role"] == "formal96":
            score.require(native_root, "missing native formal custody files")
            custody = stage / "native/formal96"
            custody.mkdir(parents=True, mode=0o700)
            for name, pin in (("PLAN.json", "plan_sha256"), ("SEALED.json", "seal_sha256")):
                raw = acquisition.regular(native_root / name)
                score.require(acquisition.sha(raw) == binding[pin], "formal custody files changed")
                (custody / name).write_bytes(raw)
            formal_sources = acquisition.formal_sources(custody, binding)
            score.require(set(formal_sources) == set(observed_pcm), "incomplete native formal lineage")
            for r in evidence["rows"]:
                r["native_source"] = formal_sources[r["id"]]
            evidence["rows_sha256"] = score.object_hash(evidence["rows"])
        evidence["native_acquisition"] = binding
        path.unlink()
        evaluator.write(path, evidence)
        gate_path = stage / "GATE.json"
        if design["role"] != "formal96":
            gate = evaluator.read(gate_path)
            gate["evidence_sha256"] = score.object_hash(evidence)
            gate["native_acquisition"] = binding
            gate_path.unlink()
            evaluator.write(gate_path, gate)
        output.mkdir(mode=0o700, exist_ok=False)
        for file in sorted(stage.iterdir(), key=lambda p: p.name == "GATE.json"):
            file.rename(output / file.name)
    return status


def main(argv):
    guard = argparse.ArgumentParser(prog="final-ipa registration", add_help=False, allow_abbrev=False)
    guard.add_argument("--source-registration", type=Path)
    guard.add_argument("--source-registration-sha256")
    guard.add_argument("--calibration-run", type=Path)
    guard.add_argument("--g1-gate", type=Path)
    guard.add_argument("--g1-gate-sha256")
    guard.add_argument("--native-journal", type=Path)
    gate, forwarded = guard.parse_known_args(argv)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--design-sha256")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--lock-sha256")
    args, _ = parser.parse_known_args(forwarded)
    if "-h" in forwarded or "--help" in forwarded:
        guard.print_help()
        return evaluator.main(forwarded)
    score.require(bool(gate.source_registration) == bool(gate.source_registration_sha256),
                  "independently pinned source registration required")
    registration = gate.source_registration or SOURCES
    raw_pin = gate.source_registration_sha256 or SOURCES_SHA
    score.require(score.file_hash(registration) == raw_pin, "source registration hash")
    registered = evaluator.read(registration)
    score.require(registered["protocol_sha256"] == score.file_hash(score.REGISTRY)
                  and registered["scorer_sha256"] == score.scorer_hash()
                  and registered["worker_sha256"] == score.object_hash(evaluator.expected_worker()),
                  "registered scorer/worker bundle differs from executable")
    role = role_for_design(registered, args.design_sha256)
    cal_pin = registered["preregistered"]["scorer_calibration"]["design_sha256"]
    if role != "scorer_calibration":
        score.require(cal_pin != STOPPED_CALIBRATION, "registered calibration stopped before G1 blind")
        calibration_lock(gate.calibration_run, cal_pin, args.lock, args.lock_sha256)
        if role != "scorer_blind":
            verify_blind_pass(gate.g1_gate, gate.g1_gate_sha256, registered, args.lock_sha256)
            require_voxcpm_native_journal(gate.native_journal)
    # Resolve actual private role only after all four native seals have passed.
    # This extra offline inspection makes a wrongly assigned registration fail before
    # handing off to the frozen evaluator; it adds zero neural forward calls.
    d, pcm, _, _ = evaluator.read_native(args.run, args.design, args.design_sha256)
    score.require(d["role"] == role and d["batch_id"] == registered["preregistered"][role]["batch_id"],
                  "sealed private role differs from registered public role")
    if role in acquisition.MOTHERS:
        binding = acquisition.verify_batch(gate.native_journal, d, pcm, registered)
        return release_acquisition(forwarded, args.output, d, pcm, binding, gate.native_journal)
    return evaluator.main(forwarded)
