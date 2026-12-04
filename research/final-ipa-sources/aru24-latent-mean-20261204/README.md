# ARU24 matched acoustic-latent mean experiment

Study: `aru24-acoustic-latent-mean-20261204`.

One complete paired source experiment actually ran on the same 24 opened
programs. Removing the sampled acoustic-latent contribution improves control
rejection from 7/8 to 8/8 and reduces each target's non-target accepts from 1/22
to 0/22. Named correspondence remains **14/16**: one wrong named acceptance
remains and another named program is rejected. The full panel is still
incomplete, and no source or model is promoted.

## Prospective private plan and sole factor

[registration-summary.json](registration-summary.json) is a public aggregate
summary written after execution. The exact private plan, code, focused tests
and independent review were saved at `2026-12-04T15:31:37.339431+08:00` and
independently downloaded before the sole source attempt began at
`2026-12-04T15:32:34.710069+08:00` (Asia/Shanghai). This is not prospective
public Git registration. The private plan SHA-256 is
`8e5eb04379cd6b726168cf5edee28659850b22ea4b6398b56acc4a34a9fc616d`.

All 24 programs, phone IDs, speaker IDs, native seeds and execution order match
the [complete prior ARU24 experiment](../aru24-20261204/README.md). New opaque
IDs have an immutable private pair map. The only synthesis input change is
`scales[0]: 0.667 -> 0.0`. Length scale remains 1.0 and duration-noise scale
remains 0.8. No row, condition or preset is selected after seeing its result.

The original and duration-observed ONNX graphs, runtime, thread settings and
canonicalization remain fixed. Observe, score and source watchdog code are
byte-identical to the prior execution. The source wrapper adds exact pair
binding and required duration/length checks. The evaluation driver requires
all 24 successful pair seals before opening the anonymous observer batch.

The fixed source is Piper ARU medium, revision
`217ddc79818708b078d0d14a8fae9608b9d77141`, original ONNX SHA-256
`9e74d089a8563f8b2446426d01becb046cd3c3bfbafe1a20fd03a9a79bd82619`.
Both opened presets belong to one Piper VITS checkpoint fine-tuned from Lessac
medium; their two native embedding rows are distinct. This introduces no new
preset, independent engine family or physical-holdout qualification.

The official [Liverpool DataCat entry](https://datacat.liverpool.ac.uk/681/)
describes 12 British English talkers; its
[README](https://datacat.liverpool.ac.uk/681/2/ARU_Speech_Corpus_Read_Me%20v_1_1.pdf)
places the recordings in 2017 and provides anonymized demographic metadata.
It supplies no ARU-to-VCTK physical identity crosswalk. Cross-corpus donor
nonoverlap therefore remains **UNKNOWN**. The catalogue labels the corpus
archive CC BY 3.0 and the README CC BY 4.0; the preserved
[Piper model card](https://huggingface.co/rhasspy/piper-voices/blob/217ddc79818708b078d0d14a8fae9608b9d77141/en/en_GB/aru/medium/MODEL_CARD)
states CC BY 4.0. These separate notices are retained as given. Only metadata
was inspected; no human recording archive was downloaded or imported.

## Required source invariant actually passed

All 24 new raw duration tensors match their baseline tensors byte-for-byte,
including dtype and shape. All 24 native waveform sample counts match. All 24
native waveforms and canonical PCM values differ from baseline. Original
returned tensors were saved before validation; no retry, replacement, new
canary, waveform repair or gap fill occurred.

An independent static traversal of the exact 2,749-node graph confirms that
the acoustic scale and acoustic random-normal branch are absent from duration
ancestry, while length scale, duration-noise scale and its random branch are
present. Runtime equality was then checked against every actual first return;
it was not assumed from that traversal. This establishes the registered
pairing conditions, not phonetic truth.

Source generation took 37.8135 seconds. The complete canonical panel has the
same 21.1425625-second duration as baseline. All 24 PCM/WAV hashes are unique.
Deduplication against all 14,061 historical native/canonical/alternate aliases
finds zero collisions. The 58 fresh aliases extend a separate immutable history
to 14,119 entries; old histories are unchanged.

## Full 24-row evaluation and paired outcome

[execution-result.json](execution-result.json) records every denominator,
complete condition table, paired transition and evidence commitment. The sole
evaluation completed in 334.0143 seconds, with 96 original observer returns,
48 encoder returns and 24 frozen R35 decisions. Source intentions were joined
after anonymous outputs were sealed.

| Complete panel metric | Baseline | Acoustic scale 0 |
|---|---:|---:|
| Named own support | 14/16 | 14/16 |
| Controls rejected | 7/8 | 8/8 |
| Wrong named acceptances, including controls | 3 | 1 |
| MERO own support | 2/2 | 2/2 |
| VOSEN own support | 2/2 | 2/2 |
| MERO non-target accepts | 1/22 | 0/22 |
| VOSEN non-target accepts | 1/22 | 0/22 |
| Native replay byte-exact to original observer | 24/24 | 24/24 |

All 21 previously correct outcomes remain correct. One wrong control acceptance
becomes a correct rejection; one wrong named acceptance becomes a named
rejection; one wrong named acceptance remains wrong. Correct correspondence
increases from 21/24 to 22/24, with zero correct-to-incorrect transitions.
Exactly two final decisions change. Rejection of a name does not count as
identifying that name correctly. The aggregate table retains all twelve
conditions and both presets rather than selecting the better panel.

Qwen, Whisper and Parakeet return 24 nonempty observations each. Phoneme returns
23 nonempty sequences and one empty sequence. The empty return and its full
logits remain included. Neither nonempty ASR nor observer agreement establishes
independent acoustic truth. Native numerical replay is byte-exact on all 24
rows, with maximum absolute and mean errors 0 and minimum argmax agreement 1.
The original tolerances, weights and cutoffs remain fixed: MERO/VOSEN 0.15,
other named cutoffs 0, and strict `margin > cutoff`. There are zero fit calls.

The whole 24-row phone diagnostic retains the original phone-only and
phone-plus-following-blank intervals with fixed 0/20/40 ms padding. All 144 paired
views are present: 140 have frames and four remain empty in both rounds.
Corresponding interval boundaries and frame counts match exactly. Greedy
sequences change on 22/24 rows. The evidence supports sensitivity to acoustic
latent variation at fixed nominal duration; it does not show that both
intended-Z contrasts or all articulation errors were repaired. Related CTC
shares the native encoder family with the scorer. No row is relabeled,
filtered, accepted through a new CTC gate or used for threshold tuning.
These synthetic counts are not product FRR/FAR or real-user performance rates.

## Complete preserved evidence

| Private archive | Bytes | Payloads | SHA-256 |
|---|---:|---:|---|
| Prospective plan, code, tests and review | 719,860 | 33 | `1b81b64f4a5fef47d597f1bd263665c7303e81609f1c608f1d46c0a48a1313d4` |
| Paired source first returns and new history | 4,664,533 | 409 | `0fed59db21a10e2eba5fb255d27bcc0377ec9d9d2b6b30efe048be9243b757d2` |
| Complete execution and full paired diagnostic | 128,061,663 | 1,608 | `69d17cfb841b07ec54de218edfa479b28f04fdb3585e051443f74b593398f17e` |

Every archive was independently downloaded and every payload checked. The
complete archive retains 1,589 unchanged study files, 11 diagnostic files, four
history files and three dependency receipts, plus its inventory. The result
readback binds all 1,187 evaluation files and 369 source files; the 1,594 protected
baseline/code/Gaussian-input files are also unchanged. The summaries bind the
prior complete ARU24 execution and original source asset archives.

Independent full-result SHA-256:
`373a336abcd66f7b16ffa898a773cf53c5485c1124b175dd88d67f574f10ff39`.
Complete paired-result SHA-256:
`b0d603e7bfdfa60c7f71571e08c3917ce893b04185b91effc93675d67ebc4578`.
Full 24-row phone-diagnostic SHA-256:
`ac63c0786f4d82e446d2767fd91fe743dccf72822b82cec0a8b5c6861222476a`.
Final persistence-receipt SHA-256:
`a15178f498e531f7ce1254cc4805387221efe5a1867c30c4c8199a5e9ebc3499`.

These new waveforms/results do not enter the already frozen Gaussian arm's
fit, scale estimation or qualification. This remains matched engineering on
opened voices, with no source qualification, formal G1, training admission,
candidate promotion, INT8 product export, real-user far-field claim or SSC305
hardware acceptance. R40 remains paused, unregistered and without source
audio; the original R36/R37 formal stops remain terminal.
