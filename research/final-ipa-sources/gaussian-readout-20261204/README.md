# Actual fixed Gaussian scorer readout

Study: `fixed-gaussian-readout-20261204`.

One fixed nonlinear readout experiment actually completed. It **fails the
predeclared development qualification**: named own support remains **91/96**,
wrong named acceptances remain **3**, and VOSEN false accepts increase from
**0/132 to 1/132**. The full development checkpoint is retained. Frozen R35
remains the comparison incumbent; no candidate is promoted.

## Timing and immutable scope

[development-registration.json](development-registration.json) is a public
aggregate written **after execution**. The exact private plan, code and final
independent review were saved and independently downloaded before the sole
attempt. Private preregistration readback finished at
`2026-12-04T07:32:16.835024+00:00`; execution started at
`2026-12-04T07:33:26.798820+00:00` and completed at `2026-12-04T07:34:34.807183+00:00`.
These correspond to 15:32:16, 15:33:26 and 15:34:34 on December 4 in
Asia/Shanghai. This is not a claim of prospective public Git registration.
The final private plan SHA-256 is
`40a356387b678e750fbc0fe867b62f60fd2e8dad0272e02010442809272ad717`.

Two pre-execution review corrections removed unnecessary exact floating-point
audit comparisons. Bias recomputation and decision margins use the already
declared strict `<1e-8` numerical bound; prediction/raw identities remain exact,
and the 25-score cold replay bound and all performance gates are unchanged.
The superseded preparation and initial review are preserved as never-executed
records. Twelve focused tests passed before the sole actual attempt.

All 909 historical rows and all 144 opened R36/R37 rows remain included:
1,053 rows in 60 canonical voice groups. The old 54 groups include three eSpeak
definitions; this is not a claim of 60 independently verified people. Each of
the six new canonical VCTK people contributes 24 rows spanning both generators
and both rounds. Each fold trains on 909 original plus 120 other opened rows
and holds all 24 rows of one new person. The complete 144-row held set is covered
once, including all 96 names and 48 controls. Current known BLIND, G5 and future
CAL canonical groups are excluded. Cross-corpus physical identity overlap
remains unknown beyond the known canonical mappings.

## One kernel change

The sole factor replaces all thirteen original weighted linear head kernels
with Gaussian kernels on the same raw saved dual-encoder windows. There is
one thirteen-class global head and twelve pair heads. For each head, the
squared distance is the original equal-weight English/native metric, and
`K(x,z) = exp(-d²(x,z) / (2 * median_train_pair_d²))`.

The bandwidth median uses only that head's training support set in that fold.
It includes every upper-triangle off-diagonal distance, including zeros.
The global head uses all training rows; a pair head uses its two classes only.
Nonpositive or nonfinite bandwidth is a terminal technical failure. Squared
distances below `-1e-10` fail before only tiny negative roundoff is clipped.
There is no bandwidth grid, threshold search, row selection, fitted feature
normalization or R39 window centering.

Original targets, training-only centering, unpenalized bias, ridge `0.025`,
English/native weights `0.5/0.5`, decision mix `0.75`, MERO/VOSEN cutoffs `0.15`,
other cutoffs `0`, and strict `margin > cutoff` stay fixed. Numerical runtime
and BLAS thread pins stay at `1`. No new source, observer or encoder call occurs.
Frozen R35 is the qualification reference; R38 and R39 are report-only
comparisons. The complete opened ARU12 and original ARU24 panels enter neither
fit, bandwidth estimation nor qualification. The separately generated new
paired ARU source is outside this experiment.

This tests nonlinear decision capacity for complete-word/partial controls and
phonetic interactions. It adds no missing phonetic information and does not
assume that source/native-encoder ambiguities are repaired. Program-intent
labels and CTC evidence are not independent phonetic truth.

## Actual result

[development-result.json](development-result.json) records one
**68.0045-second** complete attempt, including validation and cold replay.
All **7/7/7 fits** and **91/91/91 head solves** attempted, returned and completed
once. The seven fits comprise six held-person fits and one full 1,053-row fit;
there is no duplicate final export fit or automatic retry.

| Complete held-person metric | Gaussian | Frozen R35 | R38 report-only | R39 report-only |
|---|---:|---:|---:|---:|
| Named own support | 91/96 | 91/96 | 90/96 | 92/96 |
| Wrong named acceptances | 3 | 3 | 3 | 3 |
| Controls rejected | 48/48 | 48/48 | 48/48 | 48/48 |
| MERO own support | 12/12 | 12/12 | 11/12 | 12/12 |
| VOSEN own support | 10/12 | 10/12 | 10/12 | 11/12 |
| VOZEN own support | 9/12 | 9/12 | 9/12 | 9/12 |
| Other five named classes | 12/12 each | 12/12 each | 12/12 each | 12/12 each |
| MERO false accepts | 0/132 | 0/132 | 0/132 | 0/132 |
| VOSEN false accepts | 1/132 | 0/132 | 0/132 | 0/132 |

Exactly **two acceptance labels change** versus R35. One intended VOSEN that
R35 incorrectly accepted as VOZEN is now rejected as OTHER. Another intended
VOZEN that R35 rejected as OTHER is now incorrectly accepted as VOSEN. The
first removes a wrong acceptance; the second introduces a target false accept.
The unchanged total of three wrong acceptances does **not** mean that the same
three errors all remain unchanged.

Qualification fails its zero-wrong and zero-target-false-accept requirements.
VOZEN remains below 10/12 overall, with FastPitch VOZEN at 3/6 against the 4/6
floor. All eight supports are nondecreasing versus R35, but there is no strict
support gain or decrease in total wrong acceptances, so the required improvement
condition also fails. These synthetic counts do not establish streaming FAR
per hour or real-user wake-up performance.

## Portable checkpoint and report-only panels

The actual checkpoint is **316,133,225 bytes**, SHA-256
`d14024bb97d3c3405f627fb1eb650532532ba1b06d413e4261033d2a10be688c`. It stores one complete set of 1,053 float32 dual
support features plus head indices, fixed bandwidths, dual coefficients, bias,
centering statistics and pinned metadata. Fold returns retain coefficients
and indices without duplicating support banks. This is a new offline Gaussian
model type; the old linear-weight ABI is not preserved.

A fresh process loaded only this checkpoint for features/scales and replayed
all 1,053 scores. Maximum absolute score difference was
`3.907985046680551e-14`, below the fixed `<1e-8` bound.
Prediction/raw identities match exactly and margin differences satisfy the
same bound. The independent review verifies saved score/state/support joins
without additional fitting, feature kernels or model inference.

| Opened report-only panel | Names accepted correctly | Controls rejected | MERO false accepts | VOSEN false accepts |
|---|---:|---:|---:|---:|
| ARU12 | 8/8 | 4/4 | 0/11 | 0/11 |
| Original ARU24 | 14/16 | 7/8 | 1/22 | 1/22 |

All 36 acceptance labels match frozen R35 on these two panels. They are full
opened regressions, with physical cross-corpus overlap unknown; they provide
no fresh blind evidence. No subset or preset is selected by its outcome.

## Preserved evidence

| Private package | Bytes | Payloads | SHA-256 |
|---|---:|---:|---|
| Reused complete opened inputs | 43,701,567 | 15 | `acfdea2159f06ec817f7eedc770105def086922ce12af9741aef3a3fe14a58f1` |
| Final prospective plan/code/reviews and superseded preparation | 251,695 | 26 | `9205af970551804a5fc46d5424af8ff7b39bc47eae19269ced2d5e201e3986d9` |
| Complete actual execution and portable checkpoint | 319,788,897 | 705 | `0c034a9cf4a88049be61582a2a3335ee7463499decc7e39abd321776d923058b` |

The complete actual archive was independently downloaded and all 705 payloads
verified. It retains all 700 study files, including every fit/head first return,
logs, cold replay, the independent result receipt and its verifier. Independent
result receipt SHA-256 is
`0fac91ba2cac42bb2aa9c57ac73b0cc74894ed2bb520811983c8bf8351ba416a`; execution persistence readback
SHA-256 is `424f70ffdecc61e27b7141a596f2cfe035a04f2a3e172fc6c291d30fef4a17c3`.
All 97 prospective dependencies and 9,925 original/reference files remain
unchanged. Checkpoint supports, original row identifiers and private storage
identities remain private.

The original formal stops remain terminal. This experiment opens no current
BLIND or G5 audio and does not activate the paused formal R40 draft. The
Gaussian candidate is not promoted. Its checkpoint is an offline pronunciation
readout, not the 43,876-parameter product KWS model, an INT8 deployment, a formal
G1 pass or SSC305 hardware acceptance.
