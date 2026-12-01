"""Read back one native VoxCPM call and deterministically derive the observed PCM."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
from importlib.metadata import version
import io
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import wave

SPEEDS = {"slow": "0.92", "normal": "1.00", "fast": "1.08"}
MOTHERS = {"voxcpm_targets": 8, "voxcpm_nears": 22, "voxcpm_confirmation": 32, "formal96": 80}
ROWS = {**MOTHERS, "formal96": 96}
HEX = re.compile(r"[a-f0-9]{64}\Z")
IDENTIFIER = re.compile(r"[a-f0-9]{32}\Z")
PROBE = Path(__file__).resolve().parents[1] / "research/voxcpm-v7-input-probe"
NAMES = {
    "MERO": ("Mero", "M EH1 R OW0"), "MIRO": ("Miro", "M IY1 R OW0"),
    "NERO": ("Nero", "N EH1 R OW0"), "MEMO": ("Memo", "M EH1 M OW0"),
    "VOSEN": ("Vosen", "V OW1 S AH0 N"), "BOSEN_S": ("Bosen", "B OW1 S AH0 N"),
    "VOZEN": ("Vozen", "V OW1 Z AH0 N"), "BOSEN_Z": ("Bosen", "B OW1 Z AH0 N"),
}


def need(test, reason):
    if not test:
        raise ValueError("VoxCPM acquisition: " + reason)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def regular(path, maximum=64 * 1024 * 1024):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
         and 0 < path.stat().st_size <= maximum, "missing or nonregular evidence")
    return path.read_bytes()


def only_object(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "duplicate journal key")
        result[key] = value
    return result


def parse(data):
    return json.loads(data, object_pairs_hook=only_object)


def pinned(path, expected):
    raw = regular(path)
    need(sha(raw) == expected, "independent custody digest mismatch")
    return parse(raw)


def pcm16(data):
    with wave.open(io.BytesIO(data)) as wav:
        n = wav.getnframes()
        need(wav.getsampwidth() == 2 and wav.getnchannels() == 1 and n > 0, "invalid PCM16 mother/reference")
        pcm = wav.readframes(n)
        need(len(pcm) == n * 2, "incomplete PCM")
        return wav.getframerate(), pcm


def active_span(pcm):
    """Absolute PCM16 threshold, returned as a half-open sample interval."""
    first = last = None
    for i, (value,) in enumerate(struct.iter_unpack("<h", pcm)):
        if abs(value) >= 256:
            if first is None:
                first = i
            last = i
    need(first is not None, "no active signal at the registered threshold")
    return [first, last + 1]


def original_encoder(directory):
    spec = importlib.util.spec_from_file_location("voxcpm_original_input_probe", PROBE / "verify.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    need(version("transformers") == "4.46.3" and version("tokenizers") == "0.20.3",
         "original tokenizer runtime mismatch")
    for name, digest in probe.ASSETS.items():
        need(sha(regular(directory / name)) == digest, "original tokenizer asset mismatch")
    return probe.official_encoder(directory / "utils.py", directory)


def native_record(log):
    values = {}
    for marker in (b"V7_DECODE ", b"V7_NATIVE "):
        lines = [line[len(marker):] for line in log.splitlines() if line.startswith(marker)]
        need(len(lines) == 1, "expected exactly one native decode and one acquisition")
        values[marker] = parse(lines[0])
    record = values[b"V7_NATIVE "]
    need(record["schema"] == "voxcpm-native-acquisition-v1"
         and record["decode"] == values[b"V7_DECODE "], "native decode return mismatch")
    return record


def verify_mother(expected, runtime, encoder, reference, stderr, mother):
    record = native_record(stderr)
    text, prompt = expected["input_text"], expected["prompt_text"]
    ids = encoder(text)
    conditioning = encoder(prompt + text) + [101]
    need(ids and 0 not in ids and 0 not in conditioning
         and ids == expected["target_ids"] == record["target_ids"]
         and conditioning == expected["conditioning_ids"] == record["conditioning_ids"],
         "actual token IDs differ from preregistration or original tokenizer")
    need(sha(text.encode()) == record["effective_text_sha256"]
         and sha(prompt.encode()) == record["prompt_text_sha256"], "text operands")
    _, donor = pcm16(reference)
    need(sha(reference) == expected["reference_wav_sha256"] and
         sha(donor) == expected["prompt_pcm_sha256"] == record["prompt_pcm_sha256"], "clone operands")
    for key in ("backend", "binary_sha256", "gguf_sha256", "cfg_value", "threads", "inference_timesteps"):
        need(record[key] == runtime[key], "runtime operand " + key)
    need(record["backend"] == "cpu" and all(HEX.fullmatch(record[k]) for k in ("binary_sha256", "gguf_sha256")),
         "registered native CPU backend required")
    decode = record["decode"]
    need(type(expected["seed"]) is int and 0 <= expected["seed"] <= 2**32-1
         and type(decode["seed"]) is int and decode["seed"] == expected["seed"] and decode["target_tokens"] == len(ids)
         and type(decode["max_frames"]) is int and decode["max_frames"] == min(6 * len(ids) + 10, 2000)
         and decode["stop_ignored"] is False and decode["reached_frame_limit"] is False
         and type(decode["stop_step"]) is int and 0 <= decode["stop_step"] < decode["max_frames"]
         and decode["generated_frames"] == decode["stop_step"] + 1, "seed, stop or frame limit")
    rate, pcm = pcm16(mother)
    need(rate == record["rate"] == 44100 and record["channels"] == 1 and record["samples"] * 2 == len(pcm)
         and sha(mother) == record["mother_wav_sha256"] and sha(pcm) == record["mother_pcm_sha256"],
         "native waveform return")
    return {"native_samples": len(pcm) // 2, "active_samples": active_span(pcm),
            "mother_pcm_sha256": sha(pcm), "mother_wav_sha256": sha(mother), "stderr_sha256": sha(stderr)}


def postprocess(wav, speed, crop, ffmpeg, reference_hash):
    need(speed in SPEEDS and sha(regular(Path(ffmpeg).resolve())) == reference_hash, "postprocessor identity")
    # The executable comes from the replay environment, never the evidence bundle.
    args = [ffmpeg, "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0", "-filter:a",
            "atempo=" + SPEEDS[speed], "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
    pcm = subprocess.run(args, input=wav, capture_output=True, check=True, timeout=180).stdout
    if crop is not None:
        need(isinstance(crop, list) and len(crop) == 2 and all(type(i) is int for i in crop)
             and 0 <= crop[0] < crop[1] <= len(pcm) // 2, "registered crop outside output")
        pcm = pcm[2 * crop[0]:2 * crop[1]]
    need(pcm and len(pcm) % 2 == 0, "invalid postprocessed waveform")
    return pcm


def validate_source(row, mother, speed, crop):
    label, arm = row["condition_id"], row["arm"]
    need(row["voice_family"] == mother["voice_family"] and row["seed"] == mother["seed"] and
         row["input_text"] == mother["input_text"] and row["prompt_text"] == mother["prompt_text"] and
         row["reference_wav_sha256"] == mother["reference_wav_sha256"] and speed == row["speed"] and
         crop == row.get("crop_16k"), "design and acquisition operands differ")
    if label in NAMES:
        spelling, phones = NAMES[label]
        template = {"spelling": f"Hey {spelling}.", "explicit": f"{{HH EY1}} {{{phones}}}."}
        need(arm in template and mother["input_text"] == template[arm] and crop is None, "named input mapping")
    if label == "PARTIAL":
        need(crop is not None and row.get("partial_family") in ("MERO", "VOSEN"), "partial crop/identity")
    elif label not in NAMES:
        need(crop is None, "unregistered crop on complete condition")


def verify_batch(root, design, observed_pcm, registration):
    """Replay independently committed plan and private release seal, after a genuine G1 pass."""
    role = design["role"]
    need(root and Path(root).is_dir() and role in MOTHERS, "unsupported native evidence directory or role")
    root = Path(root)
    registered = registration["preregistered"][role]
    acquired = registration.get("native_acquisitions", {}).get(role)
    need(isinstance(acquired, dict) and registered.get("native_plan_sha256"), "independent plan and acquisition pins")
    plan = pinned(root / "PLAN.json", registered["native_plan_sha256"])
    seal = pinned(root / "SEALED.json", acquired["seal_sha256"])
    need(plan["schema"] == "voxcpm-native-plan-v1" and seal["schema"] == "voxcpm-native-seal-v1"
         and seal["plan_sha256"] == registered["native_plan_sha256"] and plan["role"] == role and
         plan["batch_id"] == design["batch_id"] == registered["batch_id"] and
         plan["design_sha256"] == registered["design_sha256"], "batch, role or design pin")
    mothers, rows = plan["mothers"], plan["rows"]
    ids = {r["id"] for r in design["rows"]}
    need(len(rows) == len(ids) == ROWS[role] and set(rows) == ids == set(observed_pcm) == set(seal["rows"])
         and len(mothers) == MOTHERS[role] and set(mothers) == set(seal["mothers"])
         and all(IDENTIFIER.fullmatch(i) for i in (*ids, *mothers))
         and {r["parent_id"] for r in rows.values()} == set(mothers), "mother/row universe")
    encoder = original_encoder(root / "tokenizer")
    ffmpeg = shutil.which("ffmpeg")
    need(ffmpeg is not None, "missing trusted postprocessor")
    native_pcm, refs, buffers = set(), {}, {}
    sources = plan["sources"]
    runtime = plan["runtime"]
    need(runtime["input_patch_sha256"] == sha(regular(PROBE / "research-input.patch")) and
         runtime["acquisition_patch_sha256"] == sha(regular(PROBE / "native-acquisition.patch")), "native source identity")
    for i, m in mothers.items():
        digest = m["reference_wav_sha256"]
        need(HEX.fullmatch(digest) and refs.setdefault(m["voice_family"], digest) == digest, "reference family")
        source = sources[m["voice_family"]]
        need(source["origin"] == "synthetic" and source["wav_sha256"] == digest
             and source["pcm_sha256"] == m["prompt_pcm_sha256"] and bool(source["rights_ref"])
             and HEX.fullmatch(source["engine_package_sha256"]), "unregistered synthetic source lineage")
        directory = root / "mothers" / i
        wav = regular(directory / "mother.wav")
        witness = verify_mother(m, runtime, encoder, regular(root / "references" / (digest + ".wav")),
                                regular(directory / "stderr"), wav)
        need(witness == seal["mothers"][i] and witness["mother_pcm_sha256"] not in native_pcm,
             "duplicate or unsealed native mother")
        native_pcm.add(witness["mother_pcm_sha256"])
        buffers[i] = wav
    need(set(refs) == set(sources) and len(set(refs.values())) == len(refs), "one synthetic clone reused across source families")
    family_cells = defaultdict(lambda: defaultdict(list))
    normal_samples = {}
    for row in design["rows"]:
        i = row["id"]
        derived = rows[i]
        parent, speed, crop = derived["parent_id"], derived["speed"], derived.get("crop_16k")
        need(parent == row["parent_id"], "registered mother changed")
        validate_source(row, mothers[parent], speed, crop)
        pcm = postprocess(buffers[parent], speed, crop, ffmpeg, runtime["ffmpeg_sha256"])
        samples = len(pcm) // 2
        need(seal["rows"][i] == {"pcm_sha256": sha(pcm), "samples": samples, "active_samples": active_span(pcm)}
             and sha(pcm) == observed_pcm[i], "postprocessed PCM differs from observed capture")
        if role in ("voxcpm_confirmation", "formal96") and row["condition_id"] in NAMES:
            need(row["arm"] == "explicit", "confirmed and formal named cells use the explicit arm")
        if role == "formal96":
            source = sources[row["voice_family"]]
            need(row["source_group_id"] == source["source_group_id"] and row["role"] == source["role"]
                 and isinstance(source["source_group_id"], str) and bool(source["source_group_id"])
                 and (row["condition_id"] in ("MERO", "VOSEN") or speed == "normal"), "formal source group, split or speed")
            if speed != "normal":
                if parent not in normal_samples:
                    normal_samples[parent] = len(postprocess(buffers[parent], "normal", None, ffmpeg,
                                                             runtime["ffmpeg_sha256"])) // 2
                need((samples > normal_samples[parent]) if speed == "slow" else
                     (samples < normal_samples[parent]), "measured tempo direction for original mother")
            need(6400 <= samples <= 28672, "formal length")
            family_cells[row["voice_family"]][row["condition_id"]].append((parent, speed, samples))
    if role == "formal96":
        need(len(family_cells) == 8 and Counter(sources[v]["role"] for v in family_cells) == {"train": 6, "development": 2},
             "formal family count or split")
        need(len({s["source_group_id"] for s in sources.values()}) == 8, "distinct formal source groups")
        for family in family_cells:
            plain = [r["input_text"] for r in design["rows"]
                     if r["voice_family"] == family and r["condition_id"] == "OPEN_PLAIN"]
            need(sorted(plain) == ["Good morning.", "Hello there."], "formal ordinary speech")

        for cells in family_cells.values():
            need(Counter({c: len(v) for c, v in cells.items()}) ==
                 {"MERO": 3, "VOSEN": 3, "BOSEN_S": 1, "BOSEN_Z": 1, "MEMO": 1, "NERO": 1, "OPEN_PLAIN": 2},
                 "formal per-family design")
            for tag in ("MERO", "VOSEN"):
                group = cells[tag]
                need(len({p for p, _, _ in group}) == 2 and {s for _, s, _ in group} == set(SPEEDS),
                     "formal target mothers and speeds")
    return {"schema": "voxcpm-native-binding-v1", "role": role, "batch_id": plan["batch_id"],
            "plan_sha256": registered["native_plan_sha256"], "seal_sha256": acquired["seal_sha256"],
            "gguf_sha256": runtime["gguf_sha256"], "mothers": len(mothers), "rows": len(rows)}


def formal_sources(root, binding):
    """Project the exact verified mother/source lineage into private formal acoustic rows."""
    need(binding["role"] == "formal96", "formal lineage applies only to the 96-row batch")
    plan = pinned(root / "PLAN.json", binding["plan_sha256"])
    seal = pinned(root / "SEALED.json", binding["seal_sha256"])
    need(plan["role"] == binding["role"] and plan["batch_id"] == binding["batch_id"]
         and seal["plan_sha256"] == binding["plan_sha256"], "formal lineage role, batch or plan mismatch")
    result = {}
    for i, row in plan["rows"].items():
        parent = row["parent_id"]
        mother = plan["mothers"][parent]
        family = mother["voice_family"]
        source = plan["sources"][family]
        result[i] = {
            "voice_family": family, "role": source["role"], "source_group_id": source["source_group_id"],
            "parent_id": parent, "mother_wav_sha256": seal["mothers"][parent]["mother_wav_sha256"],
            "reference_pcm_sha256": mother["prompt_pcm_sha256"], "engine_package_sha256": source["engine_package_sha256"],
            "speed": row["speed"], "input_text_sha256": sha(mother["input_text"].encode()),
        }
    return result


def seal_returned(root, plan_sha256, source_pin, destination):
    """Offline handoff from real returned mothers to the anonymous observation worker."""
    plan = pinned(root / "PLAN.json", plan_sha256)
    role = plan["role"]
    need(plan["schema"] == "voxcpm-native-plan-v1" and role in MOTHERS and
         plan["design_sha256"] == source_pin and HEX.fullmatch(source_pin), "preregistered acquisition role/design")
    mothers, rows = plan["mothers"], plan["rows"]
    need(len(mothers) == MOTHERS[role] and len(rows) == ROWS[role]
         and all(IDENTIFIER.fullmatch(i) for i in (*rows, *mothers))
         and {r["parent_id"] for r in rows.values()} == set(mothers), "incomplete returned batch")
    encoder = original_encoder(root / "tokenizer")
    ffmpeg = shutil.which("ffmpeg")
    need(ffmpeg, "missing trusted postprocessor")
    evidence = {"schema": "voxcpm-native-seal-v1", "plan_sha256": plan_sha256, "mothers": {}, "rows": {}}
    buffers = {}
    for i, m in mothers.items():
        digest = m["reference_wav_sha256"]
        need(HEX.fullmatch(digest), "reference file digest")
        folder = root / "mothers" / i
        buffers[i] = regular(folder / "mother.wav")
        evidence["mothers"][i] = verify_mother(m, plan["runtime"], encoder, regular(root / "references" / (digest + ".wav")),
                                                regular(folder / "stderr"), buffers[i])
    manifest = []
    # Generate the entire anonymous payload in a private temporary tree first.
    import tempfile
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "handoff"
        blind = stage / "controls/blind"
        blind.mkdir(parents=True, mode=0o700)
        for i, row in sorted(rows.items()):
            pcm = postprocess(buffers[row["parent_id"]], row["speed"], row.get("crop_16k"), ffmpeg,
                              plan["runtime"]["ffmpeg_sha256"])
            path = blind / (i + ".wav")
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            digest = sha(pcm)
            evidence["rows"][i] = {"pcm_sha256": digest, "samples": len(pcm) // 2, "active_samples": active_span(pcm)}
            manifest.append({"id": i, "pcm_sha256": digest, "samples": len(pcm) // 2, "wav_sha256": sha(regular(path))})
        need(len({r["pcm_sha256"] for r in manifest}) == len(manifest), "duplicate observed PCM")
        (blind / "manifest.json").write_text(json.dumps({"rows": manifest}, sort_keys=True) + "\n")
        seal = (json.dumps(evidence, sort_keys=True, indent=2) + "\n").encode()
        (stage / "SEALED.json").write_bytes(seal)
        destination.mkdir(mode=0o700)
        for item in stage.iterdir():
            item.rename(destination / item.name)
    return {"seal_sha256": sha(seal), "mothers": len(mothers), "rows": len(rows)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=seal_returned.__doc__)
    parser.add_argument("returned", type=Path, help="private directory with plan, tokenizer, reference and native returns")
    parser.add_argument("--plan-sha256", required=True, help="independently frozen raw PLAN.json digest")
    parser.add_argument("--design-sha256", required=True, help="independently frozen raw design digest")
    parser.add_argument("--output", type=Path, required=True, help="new private directory for SEALED.json and controls/blind")
    args = parser.parse_args()
    print(json.dumps(seal_returned(args.returned, args.plan_sha256, args.design_sha256, args.output), sort_keys=True))
