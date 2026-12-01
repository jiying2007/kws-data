# Cached phone evidence for the six registered synthetic controls

This exploratory analysis used the 24 retained native XLSR logit arrays, after the spelling-based Stage A closed. It performed zero neural forward calls. Both candidates had scored 0/4 under the registered joint gate. The results here quantify distinctions among acoustic hypotheses without spelling inputs.

| Intended target | Engine | Ranks first among six | Per-frame log margin vs strongest same-family foil | Free greedy matches |
|---|---|---:|---:|---:|
| Mero | eSpeak NG | 2/2 | +0.0102 to +0.0887 | 0/2 |
| Mero | Kokoro | 2/2 | +0.0790 to +0.0833 | 0/2 |
| Vosen | eSpeak NG | 0/2 | −0.0670 to −0.0307 | 0/2 |
| Vosen | Kokoro | 2/2 | +0.0537 to +0.0541 | 2/2 |

All eight Mero near controls and seven of eight Vosen near controls ranked their intended string first among six. Two eSpeak Vosen targets ranked the /b/ and /z/ foils first, respectively. One eSpeak /z/ foil ranked /b/ first. On the two Kokoro Vosen targets, the unconstrained frame-wise greedy transcript matched the intended segments, whose exact CTC probabilities were 3.80% and 4.03%. For these two clips, the unlisted-string mass was 96.13% and 95.88%. Every one of the 24 intended strings had lower probability than the pooled set of all unlisted strings.

The comparison sums the frozen 392-way frame probabilities over every alignment and tokenization whose normalized output is the specified string. It pools allowed /r, ɹ/ spellings and composite versus split segment tokens. It collapses consecutive equal IDs before removing special symbols, matching the observer's decoding convention. Six disjoint hypotheses account for known targets and four foils. The complement represents all other strings; the corresponding odds reflect model uncertainty and label-space size. They are not calibrated probabilities of human-perceived correctness. The free greedy transcript and most probable frame alignment supply additional unconditional references. No stress or pronunciation-naturalness judgment is inferred.

The per-frame margins use natural logarithms. Both Kokoro styles share two base packs. Four intended targets per candidate, two engines and zero independently calibrated thresholds cannot support an absolute acceptance claim. New evaluation must freeze its competitor list, open-set features and decisions before testing fresh synthesized material. These post-hoc results do not change the earlier acceptance state or authorize training.

## Reproduce

The public JSON contains two-item aggregate counts and ranges for each engine and intended cell. It binds the registered A rows and the native phoneme seal by SHA-256. Native transcripts, waveforms and logits stay private. With the confidential Stage A archive extracted, use its `verified-projection` directory.

```sh
python3 ctc_phone_evidence.py --self-test
python3 ctc_phone_evidence.py --private-root /path/to/extracted-evidence --public /path/to/extracted-evidence/verified-projection --output reproduced.json
```

The script uses NumPy and SciPy. The resulting aggregate JSON reproduces byte-for-byte with the retained data. Its dynamic program agreed with 173 exhaustive tiny-path comparisons including repeated IDs, equivalent token strings and multi-symbol tokens. Each scored item is rebound to its native seal, PCM and logit hashes before scoring.
