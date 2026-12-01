# Synthetic minimal-pair control experiment A

The clean run generated 24 distinct full waveforms and made 96 native inference calls. Each of the four fixed observers returned and saved all 24 captures. The registered diagnostic gate failed for both candidates. Stage B, formal corpus admission, training, and product qualification remain closed under this protocol.

| Per candidate | Combined target support | Qwen | Whisper | Parakeet | Phoneme | Own near controls falsely supported | Opposite target falsely supported |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mero | 0/4 | 1/4 | 0/4 | 0/4 | 0/4 | 0/8 | 0/4 |
| Vosen | 0/4 | 0/4 | 0/4 | 0/4 | 2/4 | 0/8 | 0/4 |

Kokoro gave full requested segment support for the Vosen target and both Vosen near controls, each 2/2. Every eSpeak cell scored 0/2 on its requested segments. The two novel Kokoro research styles are fixed 3:1 and 1:3 style-pack blends of historically training-only af_river and am_liam, sharing source ancestry. No human audio, evaluation-role assets or earlier campaign waveforms were imported. All samples are permanently research-only.

The prospective design was committed at `fad7a32b`. The initial renderer marked one eSpeak call started, then crashed in the Python callback before any audio was captured. It produced no benchmark and no observation. A retained callback reference fixed the issue. A neutral word smoke check ran once per eSpeak style and the clean 24-item batch was registered at `7b280a35` before synthesis. The randomized blind manifest SHA-256 is `d8ac7bf5675351ac545dc6631e7fa723174fa70191322ca5ee2423ff5ab72f53`. The four providers made no warm-up or retry inference calls.

## Reproduce the public arithmetic

Run this command from the repository root. It needs only Python's standard library. Public rows expose per-input booleans, hashes, intended cell codes and research style. Raw transcripts and logits remain in the restricted evidence package.

```sh
python3 -I -S -B research/synthetic-controls-v7/readback.py verify research/synthetic-controls-v7/public
```

## Recheck the restricted evidence

In an authorized copy of the private archive, run `python3 -I -S -B code/readback.py project . check`. This verifies all four seals, WAV/PCM hashes and native returned checkpoints, recomputes phoneme frame maxima from persisted logits, and compares exact normalized outcomes after opening the intent mapping. The resulting rows and result are byte-reproducible. Positive, near-negative and cross-word denominators are kept separate.

## Native execution

`render.py` creates a new, exclusive output directory with an anonymous WAV manifest and a separately held intent map. The raw eSpeak route uses explicit mnemonics. Kokoro uses the pinned floating-point KModel with direct phonemes, verified style packs and no automatic G2P. `prepare_weights.py` fetches and verifies the registered model files; it never opens study audio. `build_blind.py` stages the original native text decode, feature extractor, CTC and logits paths in a label-free worker. Only asset access changes from downloading during model initialization to verifying already pinned local files.

For each provider, the worker requires exactly CPython 3.12.16 and the full matching `automation/runtime-locks/voxcpm-*.txt` distribution inventory. `run_blind.sh` mounts only this runtime, pinned weights, blind inputs, neutral code and a fresh provider-specific writable output. Network connections are disabled before weights or audio are opened. All four seals are required before private projection. Reusing a study item after its native call began is rejected. The published numbers came from a local CPU run, with no shared hosted-model inference calls.
