"""Explicit aggregate-only projection of the exact saved R40 CAL evidence.

The private input map is supplied separately and is never copied or printed.
No audio, array, model, BLIND design or execution entrypoint is opened.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import re

STUDY = "r40-g1-fixed-r35-phoneme-terminator-20261204"
BASE = "8dc33a5b95972bb2af7eeeebf23f87cf090d29b8"
NAMES = ("MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z")
CONDITIONS = NAMES + ("HEY", "PARTIAL", "OPEN_HEY", "OPEN_PLAIN")
ENGINES = ("coqui-fastpitch-vctk-hifigan-v2", "paddlespeech-fastspeech2-vctk-pwgan")
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
COMPONENTS = ("english", "native", "score")
PINS = {
    "census": "5c4cab9b1b6ca20e4dfe9929c6a6098b455d004f19fc04e54de1cb63d33bb415",
    "audit": "07f41d024c13b778e579fbc71bb7093cc4b35c17421b3f6cfdf949e631b553fe",
    "calibration": "78d4745fb1e61f3321f7723d92f3c18acf0b499ab33a4bc4f7153422eef00b15",
    "stop": "d0503982b673184a0d62964d05dedfc4239d170302da3e5d44f26f3b8490be80",
    "cold": "f6ab827dd7e14fdb54a8a9f3d6b74a89745b800377ac1653a09a6e9278d677ac",
    "design": "f397ecb9bc4bcb72adadd9d3afa63bb32af0b35b27c22e07d42bb519444e7ee7",
    "predictions": "6646d8ce4eb5ee636b7c159399f1f8f8d7f927084322e3ed16cbb5a5e696f825",
    "completion": "5648f8e922811b244723640b9a4253d9f39ad97fdb2657b280f080d1fe99b664",
    "inventory": "550d93ee51d3aac9ae33d4af0fad836bc710176f78e50ee7de374011364917ce",
    "registration": "93f8aea84436736d0dc1f13a140bd082ee244246e81e85bbd28210073952ccc0",
    "method": "23ff29bc20a044e36af3492429e58d5c9c4a59627204b8f293a70bc995494a90",
}


def need(value, reason):
    if not value:
        raise ValueError(reason)


def unique(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate JSON member")
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: need(False, "nonfinite JSON"))


def count(value):
    need(type(value) is int and value >= 0, "invalid aggregate count")
    return value


def flag(value):
    need(type(value) is bool, "invalid aggregate flag")
    return value


def sha(value):
    need(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid hash")
    return value


def counts(source, keys):
    return {key: count(source[key]) for key in keys}


def flags(source, keys):
    return {key: flag(source[key]) for key in keys}


def project(d):
    """Construct every public field; never forward a private object wholesale."""
    c, a, r = d["census"], d["audit"], d["calibration"]
    stop, cold, design, prediction = (d[k] for k in ("stop", "cold", "design", "predictions"))
    reg, method, complete, inventory = (d[k] for k in ("registration", "method", "completion", "inventory"))
    need(all(x["study_id"] == STUDY for x in (c, r, stop, design, reg, complete)), "study binding")
    need(c["status"] == stop["status"] == complete["status"] == "CAL_SCIENTIFIC_REJECTED"
         and r["passed"] is False and a["adjudication"]["passed"] is False, "terminal scientific failure")
    need(c["aggregate"] == r["counts"] == a["counts"], "three independent aggregate views differ")
    need(count(r["counts"]["wrong_named_acceptances"]) == count(a["adjudication"]["wrong_named_actual"])
         and a["adjudication"]["wrong_named_allowed"] == 0, "audited unchanged zero-error gate")
    need(r["protocol_sha256"] == reg["protocol_sha256"] == a["protocol_sha256"]
         and r["source_registration_sha256"] == reg["registration_sha256"] == a["registration_sha256"]
         and r["design_sha256"] == reg["design_sha256"]["scorer_calibration"] == PINS["design"], "registered evidence")
    need(r["threshold_fit_performed"] is False and a["adjudication"]["fit_performed"] is False
         and a["adjudication"]["rule_changed"] is False, "unchanged fixed criteria")
    need(method["gates"]["calibration"] == {"fit_thresholds": False, "own_support_per_engine_min": 1,
         "wrong_named_acceptances_max": 0}, "original CAL rule")
    need(inventory["all_existing_study_files_included"] is True
         and not any(Path(x["relative_path"]).name == "THRESHOLDS.json" for x in inventory["files"]),
         "no threshold lock in complete saved inventory")
    rows = design["rows"]
    predicted = {x["id"]: x["result"] for x in prediction["rows"]}
    need(len(rows) == len(predicted) == len(prediction["rows"]) == 72
         and {x["id"] for x in rows} == set(predicted), "complete unique CAL denominator")
    need(Counter(x["condition_id"] for x in rows) == Counter(dict.fromkeys(CONDITIONS, 6))
         and Counter(x["engine"] for x in rows) == Counter(dict.fromkeys(ENGINES, 36)), "complete CAL cells")
    confusion, wrong, rejected = Counter(), Counter(), Counter()
    for row in rows:
        result = predicted[row["id"]]
        intended, engine, final, raw = row["condition_id"], row["engine"], result["prediction"], result["raw"]
        need(final in NAMES + ("OTHER",) and raw in NAMES + ("OTHER",), "public decision enum")
        confusion[intended, final] += 1
        if final in NAMES and final != intended:
            wrong[engine, intended, final] += 1
        if raw in NAMES and final == "OTHER":
            rejected[engine, intended, raw, final] += 1
    matrix = [dict(intended=i, prediction=p, count=n) for (i, p), n in sorted(confusion.items())]
    need(matrix == a["confusion_matrix"] and sum(wrong.values()) == r["counts"]["wrong_named_acceptances"],
         "saved decisions and independent audit disagree")
    own = counts(r["counts"]["own_supported"], NAMES)
    by_engine = {e: counts(r["counts"]["by_engine"][e], NAMES) for e in ENGINES}
    engine_support = counts(r["counts"]["engine_support"], ENGINES)
    need(all(sum(by_engine[e].values()) == engine_support[e] for e in ENGINES)
         and all(sum(by_engine[e][n] for e in ENGINES) == own[n] for n in NAMES), "own-support closure")
    observers = {p: counts(a["observers"][p], ("attempted", "returned", "empty", "nonempty")) for p in PROVIDERS}
    need(observers == r["observer_counts"] and sum(x["returned"] for x in observers.values()) == 288
         and all(x["returned"] == x["attempted"] == x["empty"] + x["nonempty"] == 72 for x in observers.values()),
         "complete original observers")
    components = {phase: {k: counts(c["component_actual_counts"][phase][k], ("attempted", "returned", "completed"))
                         for k in COMPONENTS} for phase in ("initial", "planned_CAL_cold")}
    need(all(v == 72 for phase in components.values() for component in phase.values() for v in component.values()),
         "initial and prospectively required cold returns")
    need(cold["rows"] == 72 and cold["features_byte_identical"] is True and cold["predictions_identical"] is True,
         "original cold receipt")
    cold_view = flags(a["cold"], ("english_row_feature_bytes_identical", "native_row_feature_bytes_identical",
                     "native_row_logits_bytes_identical", "original_readout_return_bytes_identical", "predictions_identical"))
    need(all(cold_view.values()) and a["cold"]["rows"] == 72, "independent cold byte readback")
    need(len(c["steps"]) == len(complete["completed_steps"]) == 9
         and [x["exit_code"] for x in c["steps"]] == a["execution"]["exit_codes"] == [0] * 8 + [2],
         "nine steps with terminal scientific exit 2")
    steps = []
    for index, entry in enumerate(c["steps"], 1):
        need(entry["qualified_receipt"]["sha256"] == complete["completed_steps"][index - 1]["qualified_sha256"],
             "original step qualification binding")
        steps.append(dict(sequence=index, exit_code=count(entry["exit_code"]),
                          exit_receipt_sha256=sha(entry["exit_receipt"]["sha256"]),
                          qualified_receipt_sha256=sha(entry["qualified_receipt"]["sha256"])))
    need(c["BLIND_starts"] == 0 and complete["BLIND_started"] is False
         and a["execution"]["blind_rows_decoded"] == 0 and a["execution"]["g5_data_or_identity_opened"] == 0
         and a["execution"]["retry_or_replacement"] is False and c["automatic_retries"] == 0
         and stop["resume_allowed"] is False and stop["BLIND_execution_allowed"] is False
         and stop["training_authority"] is False and complete["training_authority"] is False, "terminal scope")
    source = counts(a["source"], ("utterances", "physical_parents", "conditions", "rows_per_condition",
                    "physical_acoustic_forwards", "physical_vocoder_forwards", "policy_trigger_rows",
                    "history_hashes", "historical_or_within_batch_collisions", "new_unique_alias_hashes"))
    source["engine_utterances"] = counts(c["source_engine_utterances"], ENGINES)
    need(source["utterances"] == c["source_actual_native_call_witness_totals"]["source_utterances"] == 72
         and source["physical_acoustic_forwards"] + source["physical_vocoder_forwards"] == c["total_source_network_forwards"] == 144,
         "source utterance and network accounting")
    evidence = {key + "_sha256": PINS[key] for key in PINS}
    common = dict(study_id=STUDY, protocol_sha256=sha(reg["protocol_sha256"]),
                  registration_sha256=sha(reg["registration_sha256"]), public_registration_commit=BASE,
                  formal_G1_passed=False, formal_G2_passed=False, training_authority=False, product_qualified=False)
    result = dict(common, schema="kws-r40-cal-public-aggregate-v1", status="CAL_SCIENTIFIC_REJECTED",
        complete_planned_rows=72, named_rows=48, control_rows=24,
        own_supported=own, own_supported_per_name_denominator=6, own_support_by_engine=by_engine,
        own_supported_per_name_per_engine_denominator=3, own_support_totals_by_engine=engine_support,
        target_false_accepts={n: dict(false_accepts=count(r["counts"]["target_false_accepts"][n]),
             non_target_rows=count(r["target_non_target_denominator"][n])) for n in ("MERO", "VOSEN")},
        wrong_named_acceptances=count(r["counts"]["wrong_named_acceptances"]), wrong_named_acceptances_allowed=0,
        wrong_named_by_engine=[dict(engine=e, intended=i, prediction=p, count=n) for (e, i, p), n in sorted(wrong.items())],
        fixed_cut_rejections=[dict(engine=e, intended=i, raw=r, prediction=p, count=n)
                              for (e, i, r, p), n in sorted(rejected.items())],
        confusion_matrix=matrix, final_decision_counts=counts(r["decisions"], NAMES + ("OTHER",)),
        source=source, observers=observers, original_observer_returns=288,
        r35_component_returns=components, r35_total_component_returns=432,
        neural_encoder_forwards=288, fixed_readout_returns=144,
        cold=dict(cold_view, rows=72, saved_replays=1, prospectively_required=True, automatic_retry=False),
        execution=dict(controller_invocations=count(c["controller_invocations"]), qualified_steps=9, steps=steps,
            scientific_final_exit_code=2, automatic_retries=0, row_or_voice_or_seed_replacements=0,
            BLIND_starts=0, training_steps=0, threshold_fit_performed=False, threshold_lock_created=False),
        evidence=evidence,
        interpretation="All nine execution steps have original evidence. The final exit 2 is scientific rejection: three wrong named acceptances exceed zero. Target 0/66 counts do not override the gate and are not product FAR. OTHER remains rejection/unknown, not certified negative truth.")
    terminal = dict(common, schema="kws-r40-public-terminal-stop-v1", status="CAL_SCIENTIFIC_REJECTED",
        original_stop_sha256=PINS["stop"], original_calibration_sha256=PINS["calibration"],
        resume_allowed=False, automatic_retry=False, BLIND_execution_allowed=False,
        threshold_lock_created=False, reason="wrong_named_acceptances_exceed_fixed_zero",
        wrong_named_acceptances=result["wrong_named_acceptances"], wrong_named_acceptances_allowed=0)
    audit = dict(common, schema="kws-r40-cal-public-independent-audit-v1",
        status="PASS_AUDIT_CAL_SCIENTIFIC_REJECTED_NO_BLIND_NO_TRAINING",
        original_audit_sha256=PINS["audit"], auditor_script_sha256=sha(a["auditor_script_sha256"]),
        original_file_inventory_sha256=sha(a["original_file_inventory"]["sha256"]),
        original_files_unchanged=flag(a["execution"]["original_files_unchanged"]),
        all_saved_returns_complete=flag(a["execution"]["all_saved_returns_complete"]),
        blind_design_bytes_unchanged=flag(a["execution"]["blind_design_bytes_unchanged"]),
        blind_directory_only_design=flag(a["execution"]["blind_directory_only_design"]),
        cold=cold_view, rows=72,
        source_checks=flags(a["source"], ("exact_f64_and_f32_resampling_aliases_recomputed", "native_duration_waveform_closure_all72")),
        audit_activity=counts(a["audit_activity"], ("cold_replays", "model_forwards", "observer_calls", "optimizer_updates",
             "protected_blind_json_parses", "protocol_json_parses", "readout_calls", "source_calls", "source_plan_json_parses",
             "new_threshold_or_candidate_predictions", "saved_margin_threshold_decisions_rechecked")),
        audit_script_correction=dict(original_error_receipt_sha256=sha(a["audit_script_correction"]["original_audit_error_receipt_sha256"]),
             new_experiment_calls=count(a["audit_script_correction"]["new_experiment_calls"]),
             explanation="A saved-file audit used the wrong controller log filename extension. Its original error was preserved; only that lookup was corrected, with no experiment retry or original-artifact change."),
        interpretation="The audit confirms complete and reproducible original returns; it does not turn the failed scientific criterion into a passing G1.")
    return {"cal-result.json": result, "terminal-stop.json": terminal, "independent-audit.json": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="private logical-name to file-path map")
    parser.add_argument("--output", type=Path, required=True, help="new directory for three public projections")
    args = parser.parse_args()
    inputs = parse(args.inputs.read_bytes())
    need(set(inputs) == set(PINS) - {"registration", "method"}, "exact private input map")
    inputs.update(registration=Path(__file__).with_name("registration.json"), method=Path(__file__).with_name("source-method.json"))
    documents = {}
    for key in PINS:
        path = Path(inputs[key])
        need(path.is_file() and path.stat().st_size <= 2_000_000, "bounded saved JSON input")
        raw = path.read_bytes()
        need(hashlib.sha256(raw).hexdigest() == PINS[key], "exact saved input hash: " + key)
        documents[key] = parse(raw)
    output = project(documents)
    code_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for value in output.values():
        value["projection_code_sha256"] = code_sha256
    args.output.mkdir(mode=0o700, exist_ok=False)
    for name, value in output.items():
        with (args.output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    print("PASS: three explicit aggregate projections; no new source, model or audio execution")


if __name__ == "__main__":
    main()
