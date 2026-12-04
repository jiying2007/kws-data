# R39 actual scorer window contrast

Study: `r39-fixed-window-contrast-20261204`.

One fixed representation experiment actually fitted and retained new offline
pronunciation-scorer weights. Its complete held-person result improves named
support by one row versus frozen R35, but **fails the predeclared development
qualification**. Frozen R35 remains the incumbent. No candidate is promoted.

## Timing and fixed experiment

[development-registration.json](development-registration.json) is a public
summary written **after execution**. The exact private plan, code and independent
review were saved and independently downloaded before the sole fit attempt.
Private preregistration readback completed at
`2026-12-04T06:38:16.002788+00:00`; execution began at
`2026-12-04T06:39:02.466330+00:00`. This is not a claim of prospective public Git registration.
The private plan SHA-256 is
`088a1443cc0878279536b0bd4c845da7c36782505658c3c290a6f48542404bc4`.

The input remains all 909 historical rows plus all 144 opened R36/R37 rows:
1,053 rows in 60 canonical voice groups. The original 54 groups include three
eSpeak definitions; this does not establish 60 independently verified people.
Each of the six new canonical VCTK people contributes 24 rows spanning both
generator families and both source rounds. All 96 names and 48 controls remain
included. Six folds hold one entire new person out, with 909 original plus 120
other opened rows for training and 24 held rows. The full 144-row held set is
covered exactly once. Protected known BLIND, G5 and future CAL canonical groups
are excluded; unknown cross-corpus physical identity overlap remains unresolved.

The sole experimental change affects the twelve pair heads. Within each of the
three encoder layers, subtract the mean of the six global windows from every
one of the fifteen windows. The thirteen-class global head keeps the original
features and kernel. The transformation is sample-local and linear, with no
residual normalization or learned scale. Export folds its transpose into the
coefficients, preserving the original 45-window feature ABI. This imposes an
invariance constraint; it adds no phonetic information and does not prove
speaker removal. It can also remove useful common phonetic information.

The complete 144-row phone-evidence audit motivated a readout hypothesis: one
Paddle S/Z case disagreed with retained native CTC evidence, while two FastPitch
V/B cases remained source/native-encoder ambiguities. The arm changes no source
label and does not assume those ambiguities are repaired. Native CTC is not
independent phonetic truth.

Original fit functions, ridge `0.025`, equal English/native kernel weights,
decision mixing `0.75`, MERO/VOSEN cutoffs `0.15`, other cutoffs `0`, and strict
`margin > cutoff` acceptance remain fixed. Runtime and BLAS thread pins remain
identical to R38 (`1`). There is no threshold search, row selection, fitted
normalization, source generation, observer call or encoder call. Frozen R35 is
the qualification reference; R38 and the opened ARU12 panel are report-only.

## Actual result

[development-result.json](development-result.json) records the sole
30.6144-second attempt. All eight helper calls attempted, returned
and completed once: six held-person fits and two equivalent full-data exports,
representing seven conceptual fits. The full 1,053-row development checkpoint
is retained after qualification failure.

| Complete held-person metric | R39 | Frozen R35 | R38 report-only |
|---|---:|---:|---:|
| Named own support | 92/96 | 91/96 | 90/96 |
| Wrong named acceptances | 3 | 3 | 3 |
| Controls rejected | 48/48 | 48/48 | 48/48 |
| MERO own support | 12/12 | 12/12 | 11/12 |
| VOSEN own support | 11/12 | 10/12 | 10/12 |
| VOZEN own support | 9/12 | 9/12 | 9/12 |
| Other five named classes | 12/12 each | 12/12 each | 12/12 each |
| MERO false accepts | 0/132 | 0/132 | 0/132 |
| VOSEN false accepts | 0/132 | 0/132 | 0/132 |

One FastPitch VOSEN rejection becomes correct versus frozen R35. R39 also
recovers the MERO rejection introduced by R38. All eight supports are
nondecreasing versus R35, and strict improvement holds. Qualification still
fails because the same three wrong named acceptances remain, VOZEN is below
10/12 overall, and FastPitch VOZEN remains 3/6 against a 4/6 floor. The wrong
acceptances comprise two VOZEN-to-BOSEN_Z cases and one VOSEN-to-VOZEN case; the
S/Z disagreement is not resolved by this arm. Target 0/132 counts cannot
override those gates or establish product false-alarm rates.

Global-head OOF scores match sealed R38 exactly. The exported checkpoint is
15,473,989 bytes, SHA-256
`77d7e985c15b2d4309b3ac7634d107e8621cddaae035ba3abd7813a258e32f01`.
Its primal/dual maximum score difference is
`4.2743586448068527e-14`, and folded versus transformed primal
maximum difference is `2.8199664825478976e-14`.
The original scorer ABI is preserved. The already opened ARU12 regression
remains 8/8 names and 4/4 rejected controls; it enters neither fit nor
qualification and supplies no fresh blind evidence.

## Preserved evidence

| Private package | Bytes | Payloads | SHA-256 |
|---|---:|---:|---|
| Reused complete opened development inputs | 43,701,567 | 15 | `acfdea2159f06ec817f7eedc770105def086922ce12af9741aef3a3fe14a58f1` |
| R39 pre-execution plan, code and review | 45,677 | 12 | `0d170c36f1bef49ee3b3e8256b2217d5abd7e57c4c404c97b021c41bbc573370` |
| R39 actual fit, raw returns and checkpoint | 33,300,664 | 69 | `265c76d169296b8a9c74e7f62a7730aa19c251211515731654e087a2a9faa78d` |

All payloads were verified after independent download. The execution archive
retains all 62 R39 study files; no input banks are duplicated. Independent
result readback SHA-256 is
`1f57c57ddff0369f726e100d7ce3b9b5f4f29e619519ae616ba799a071b7490d`.
Execution persistence receipt SHA-256 is
`5781949ea97380af6ae6bb0b15ba72c1a31b45776d1ea51375bd56cf70a0d5ff`.
The JSON summaries also bind the prior R38 execution and full144 diagnostic
archives and their verified receipts. All 65 plan dependencies and 8,288
original/reference files remain unchanged: R36 3,672; R37 4,178; numerical-only
engineering 371; and R38 including opened inputs 67.

The original formal stops remain terminal, with no new BLIND or G5 audio.
These new weights belong to an offline pronunciation scorer. They are not the
43,876-parameter product KWS model, an INT8 deployment, a formal G1 pass, real-user
performance evidence or an SSC305 hardware acceptance.
