"""Compare the native research input path with the fixed Python tokenization path, without inference."""
import argparse
import ast
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import List

from transformers import LlamaTokenizerFast, PreTrainedTokenizer

ASSETS = {
    "config.json": "2459071497a422bf25fb0f47ff8bd30181dbf62ef7903b293bcff59a615eda26",
    "special_tokens_map.json": "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76",
    "tokenizer.json": "63443666e076f48a575030d4861e5bdbf64b71632b48e75d4e867c46dd980aa5",
    "tokenizer_config.json": "466575c55f0cf49530666c2e46ed14f26237dbd227ba7f4bb3bbec93df90edfc",
}
OFFICIAL_UTILS_SHA = "0fb8db0a194e5f7900208174b4aa505bfabeee1f8582dd485c625e7ddff8413f"
ORIGINAL_Q8_SHA = "2e88e1f863fb8ca88bc47fae9ac2fa948a61161df243c91684234880b03865be"
PROMPT = "Hello there. Good morning."
TARGETS = (
    "Hey Mero.", "Hey Vosen.", "{HH EY1} {M EH1 R OW0}.", "{HH EY1} {V OW1 S AH0 N}.",
    "Hello.", "{HH AH0 L OW1}", " {HH AH0 L OW1}!", "{HH  AH0 L OW1}",
    "go, stop.", "A\U0010fffdB",
)


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def official_encoder(utils_path, model_dir):
    if sha256(utils_path) != OFFICIAL_UTILS_SHA:
        raise ValueError("wrong official tokenizer wrapper")
    # The official module also imports torch. Load its byte-authenticated tokenizer
    # function alone so the zero-weight diagnostic does not depend on a neural runtime.
    tree = ast.parse(utils_path.read_bytes(), filename=str(utils_path))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mask_multichar_chinese_tokens"]
    if len(functions) != 1:
        raise ValueError("missing official tokenizer wrapper")
    namespace = {"List": List, "PreTrainedTokenizer": PreTrainedTokenizer}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(utils_path), "exec"), namespace)
    base = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    return namespace["mask_multichar_chinese_tokens"](base)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True, type=Path)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--official-utils", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=("metadata-only", "original-q8"))
    ap.add_argument("--receipt", required=True, type=Path)
    args = ap.parse_args()
    for name, expected in ASSETS.items():
        if sha256(args.assets / name) != expected:
            raise ValueError(f"wrong source asset: {name}")
    gguf_hash = sha256(args.gguf)
    if args.mode == "original-q8" and gguf_hash != ORIGINAL_Q8_SHA:
        raise ValueError("original Q8 hash mismatch")
    if version("transformers") != "4.46.3" or version("tokenizers") != "0.20.3":
        raise ValueError("incorrect reference tokenizer versions")
    reference = official_encoder(args.official_utils, args.assets)
    command = [str(args.binary.resolve()), "--inspect-input", "--model-path", str(args.gguf)]

    def probe(target, prompt, seed):
        call = command + ["--seed", str(seed), "--text", target]
        if prompt:
            call += ["--prompt-text", prompt]
        return json.loads(subprocess.check_output(call, text=True))

    mismatches = []
    unknown = 0
    comparisons = 0
    for prompt in ("", PROMPT):
        for index, target in enumerate(TARGETS):
            expected_ids = reference(target)
            expected_conditioning = reference(prompt + target) + [101]
            actual = probe(target, prompt, 29)
            if actual["target_ids"] != expected_ids or actual["conditioning_ids"] != expected_conditioning:
                mismatches.append([bool(prompt), index])
            unknown += expected_ids.count(0) + expected_conditioning.count(0)
            comparisons += 1
    noise0 = probe(TARGETS[0], "", 0)
    noise1 = probe(TARGETS[1], PROMPT, 0)
    noisemax = probe(TARGETS[0], "", 4294967295)
    seed_ok = (noise0["seed"] == noise1["seed"] == 0 and noisemax["seed"] == 4294967295
               and len(noise0["noise"]) == 8 and noise0["noise"] == noise1["noise"]
               and noise0["noise"] != noisemax["noise"])
    rejected = 0
    invalid = (["--seed", "-1"], ["--seed", ""], ["--seed", "+1"], ["--seed", "1x"],
               ["--seed", "4294967296"], ["--seed", "0", "--seed", "1"],
               ["--seed", "7", "--retry-badcase"])
    for extra in invalid:
        result = subprocess.run(command + ["--text", "Hello."] + extra, capture_output=True, text=True)
        if result.returncode and "--seed" in result.stderr:
            rejected += 1
    ok = comparisons == 20 and not mismatches and not unknown and seed_ok and rejected == len(invalid)
    receipt = {"scope": args.mode, "gguf_sha256": gguf_hash, "cpp_binary_sha256": sha256(args.binary),
               "tokenizer_assets_sha256": ASSETS, "official_wrapper_sha256": OFFICIAL_UTILS_SHA,
               "input_cases": comparisons, "mismatched_cases": mismatches, "unexpected_unknown_ids": unknown,
               "explicit_rng_probe_pass": seed_ok, "rejected_invalid_seed_cases": rejected,
               "new_tts_calls": 0, "new_observer_calls": 0, "optimizer_updates": 0,
               "outcome": "PASS" if ok else "FAIL"}
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
