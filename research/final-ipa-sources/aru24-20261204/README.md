# ARU24 actual source expansion

Study: `aru24-source-expansion-20261204`.

The complete two-preset experiment generated 24 real synthetic WAVs and ran all
four frozen observers and the incumbent R35 scorer. Its intended-program
correspondence **fails**: 14/16 names match, 7/8 controls are rejected, and there
are three wrong named acceptances in total. These comprise two mismatched named
programs and one accepted control. Each target has one false acceptance among
22 non-target programs. Every planned row and every first return is retained.

## Prospective private plan and source provenance

[registration-summary.json](registration-summary.json) is an aggregate public
summary written after execution. The exact private plan, source and evaluation
code, and independent reviews were saved at `2026-12-04T14:51:22.349157+08:00`
and independently downloaded before the sole source attempt began at
`2026-12-04T14:52:08.646286+08:00` (Asia/Shanghai). This is not a claim of
prospective public Git registration. The exact source plan SHA-256 is
`76473e82824de93026f67de573b15178f4c3b4c131ffd5b1951c71ac78eab622`.

The source is the released
[Piper ARU medium model](https://huggingface.co/rhasspy/piper-voices/blob/217ddc79818708b078d0d14a8fae9608b9d77141/en/en_GB/aru/medium/MODEL_CARD),
pinned to revision `217ddc79818708b078d0d14a8fae9608b9d77141`.
Its original ONNX file has 76,754,097 bytes and SHA-256
`9e74d089a8563f8b2446426d01becb046cd3c3bfbafe1a20fd03a9a79bd82619`.
It is a 22,050 Hz Piper VITS model fine-tuned from Lessac medium. Two previously
unused released presets in the known source ledger have two distinct native
embedding rows. Both belong to the same checkpoint and one engine family.
Embedding distinction does not establish two independently verified physical
donors, a new engine family, or a formal physical holdout. Cross-corpus physical
donor nonoverlap remains **UNKNOWN**.

Each preset receives the complete twelve-condition panel: eight named programs
and four controls. Named programs already include Hey, as did the R36/R37
programs. Partial-family assignment alternates prospectively across the two
presets. The previous opened preset is excluded. Selection does not use the
new results. Known reserved formal VCTK groups are unused. Human recording
imports remain zero.

All 24 source calls returned once, with zero retry, gap fill, clipping repair,
time stretching or new canary calls. Original native tensors, token durations,
request and return records, canonical WAVs and provenance remain preserved.
All 24 native duration clocks close, and all canonical PCM/WAV hashes are
unique. Deduplication used all 14,007 historical native/canonical/alternate
hash aliases, including the 30 aliases of the prior ARU first returns. There
are zero collisions. The 54 distinct new aliases extend the immutable history
to 14,061 entries; the earlier history is unchanged.

## Actual full-panel result

[execution-result.json](execution-result.json) binds the complete saved evidence
and independent readback. Source execution took 25.6651 seconds. The evaluation
completed in 177.2143 seconds; source intentions were joined only after all
anonymous outputs were sealed.

| Actual operation or comparison | Full-panel result |
|---|---:|
| Source first returns and real canonical WAVs | 24/24 |
| Qwen original observer returns | 24/24, zero empty |
| Whisper original observer returns | 24/24, zero empty |
| Parakeet original observer returns | 24/24, zero empty |
| Phoneme original observer returns | 24/24, zero empty |
| Frozen English encoder returns | 24/24 |
| Frozen native encoder returns | 24/24 |
| Frozen R35 readout decisions | 24/24 |
| Named own support | 14/16 |
| Controls rejected | 7/8 |
| Wrong named acceptances, including controls | 3 |
| MERO own support | 2/2 |
| VOSEN own support | 2/2 |
| MERO non-target accepts | 1/22 |
| VOSEN non-target accepts | 1/22 |
| Native replay byte-identical to retained observer logits | 24/24 |

The incumbent readout SHA-256 remains
`8234b75c1ac3dbc7f4b70fbcb9690eacccb6b00790cd0564fa84ee267b78a146`.
MERO and VOSEN retain cutoffs `0.15`; other named cutoffs remain `0`, with strict
`margin > cutoff` acceptance. There is no fitting, threshold search or row
selection. Native encoder threads are pinned and checked at 4 intra-op/1
inter-op; English remains 1/1. Native maximum absolute and mean replay errors
are both zero, and minimum argmax agreement is 1. The original numerical
tolerances remain unchanged. Numerical agreement does not imply correct
pronunciation or correct classification.

The read-only phone diagnostic covers all 24 rows and both complete panels.
It retains both phone-only and phone-plus-following-blank duration views with
fixed 0/20/40 ms padding. The retained evidence leaves source/native-encoder
ambiguity as well as a partial-completion/readout-boundary hypothesis. Native
CTC shares an encoder with this scorer and supplies no independent phonetic
truth. No observation is used to relabel, discard or accept a row, and no new
CTC gate is introduced. All four nonempty observations per row do not establish
consensus truth. These synthetic counts are not product FRR/FAR, real-user
far-field rates or a formal G1 result.

## Preserved evidence

| Private archive | Bytes | Payloads | SHA-256 |
|---|---:|---:|---|
| Plan, code and reviews before execution | 629,406 | 35 | `a892c12e6124f05aae247acdb5129114d8f5e41a0edf428b99f44bb67feb0565` |
| Native source first returns and new history | 4,580,740 | 388 | `f0548362862e5dab7fab4f49a50b73e0183e56dc9c445063158dd72dfa81ef01` |
| Complete actual execution and independent diagnostic | 127,914,972 | 1,582 | `2a6eb8872b5b925d4de0748e48e8aae64de2b7c96b91a1b6beca47317fc8ab13` |

Every archive was independently downloaded and all payload hashes checked.
The complete archive preserves 1,567 original study files, eight independent
diagnostic files, four history files and two dependency receipts, plus its
inventory. All corresponding local bytes remain unchanged. The summaries also
bind the original ARU asset archive and full 144-row source/scorer diagnostic.
The complete-result readback SHA-256 is
`97a4a9ca136f59b7a0af6d385004d5ce8565ff5a17fa49edd8e3e384a2ebb88a`;
the complete24 phone-diagnostic SHA-256 is
`538df1468bce7e69b68be0704b52880fce8d3ab44b5d5788358427019b962dd3`;
the final persistence receipt SHA-256 is
`57711613a64dc22cef09724e4eb2f6a925499f8e8a77253d691335f5b8683371`.

The new source presets have not resolved generalization. The R40 formal draft
remains paused, unregistered and without source audio. Original R36/R37 formal
stops remain terminal. Frozen R35 remains the incumbent; this experiment grants
no formal G1 pass, training admission, candidate promotion, INT8 product export
or SSC305 hardware acceptance.
