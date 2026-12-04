# R37 prospective G1 with the original observer runtime

Study: `r37-g1-fixed-r35-threadmatched-20261204`.

`registration.json` commits the complete private protocol, fresh 72-row CAL and
144-row BLIND designs, source code/assets, runtime identities, candidate and
history before any R37 source audio. Execution code is reviewed in
[kws-pipeline #900](https://github.com/jiying2007/kws-pipeline/pull/900).

The private pre-registration package was saved and independently downloaded before
publication: 16,477,277 bytes, SHA-256
`5d6a1fd168d4ed25707c11765ddf40c969b249fe51d76b9309337c9adb7302c9`.
All 38 payloads were verified, including all 32 prepared study files and the exact
dependencies on the preserved R36 studies. Both roles still contained designs only.

## Evidence for the runtime change

R36 remains stopped, as recorded in `../iteration36/execution.json`. Its ninth
native encoder return exceeded the original maximum logit difference of `0.001`.
The original phoneme observer used four intra-op threads while the R36 native
encoder used one.

Separate predeclared engineering checks kept the weights, encoder functions,
preprocessing and existing inputs unchanged. Matching four intra-op threads
produced byte-identical original-observer logits for all 72 inputs, with no
readout, labels or source generation. Those diagnostics support the runtime
change and do not promote R36 or supply fresh formal calibration evidence.

This study explicitly binds native Torch `intraop=4, interop=1`, English
`intraop=1, interop=1`, and the same three BLAS environment values of `1`.
Actual settings after model loading and around each preserved return are
verified by the initial runner, readout and cold replay.

## Fresh source cohort and unchanged gates

The same six CAL people were opened in R36. Their FastPitch/Paddle assignments
are crossed, giving six previously unused generator-parent pairs, new source
IDs and seeds, and twelve complete conditions per person. New native returns
and canonical/alternate PCM must avoid all **13,828** historical hashes,
including R36's 166 additional source aliases. No old R36 waveform or observer
record can replace a new planned CAL return.

Twelve BLIND people remain unopened in known canonical VCTK history and disjoint
from CAL and the R35 fit roster. BLIND keeps Piper/Paddle; Piper is absent from
this CAL. The twelve separate G5 people remain untouched. Physical-person
overlap between prior ARU donors and VCTK is unknown; the registry makes no
invented cross-corpus identity claim.

All eleven original R35 candidate components and the fixed cutoffs are unchanged:
MERO/VOSEN `0.15`, other names `0`, strict `margin > cutoff`. Native replay limits
remain max absolute error `0.001`, mean absolute error `0.0001` and argmax
agreement at least `0.999`.

CAL requires all 72 rows and 288 original observer returns, zero wrong named
acceptances and own-name support in both engines. Passing CAL plus a distinct
protected threshold-lock commitment is required before BLIND synthesis.
BLIND requires all 144 rows and 576 returns, each of eight names at least 10/12,
each engine at least 4/6 per name, and both target false accepts exactly 0/132.
Empty original ASR returns remain diagnostic evidence in the complete denominator.
No consensus transcript is treated as acoustic truth.

Ordered registration, passing CAL and BLIND result commitments, followed by
independent cold replay and exact gate readback, remain required. First attempts
and failures are retained; there are no automatic retries or threshold refits.

This pre-registration grants no G1 result, optimizer training authority, INT8
deployment result, SSC305 qualification or real-user performance claim.

## Actual execution: terminal verifier stop

`execution.json` records the registered attempt. All 72 new source WAVs and 288
original observer returns completed and were independently read back. Empty
returns remain in the full denominator: Qwen 0, Whisper 0, Parakeet 2 and phoneme 3.
The original English encoder, native encoder and fixed R35 readout each completed
72 rows. With the registered runtime settings, all 72 native logit arrays matched
the original observer byte for byte: maximum and mean differences were zero.

The formal verifier then stopped with `ModuleNotFoundError: No module named
'scipy'` during source verification. Its selected outer interpreter was the
phoneme observer environment, which did not contain SciPy. This happened before
any formal cold replay or calibration adjudication. The canonical failure is
retained, and R37 is terminally stopped. No blind audio was generated.

The complete stopped study is preserved in a private 392,740,014-byte package,
SHA-256 `ba34e8c2893e6c0bcbdfa06a9b985feee0881c7604c24faf9511ac82ad628841`.
All 4,184 payload hashes were independently downloaded and verified, and all
4,178 original study files remain unchanged.

## Separate engineering calibration: fixed criteria failed

`engineering-calibration.json` records a separately declared diagnosis using the
existing source environment with SciPy as the outer verifier and the original
frozen phoneme environment for the encoder child. The complete existing cohort
received exactly one cold replay: 72 English encoder returns, 72 native encoder
returns and 72 readout returns. All cold features and predictions matched the
originals exactly. No new source or observer calls, weight changes or threshold
fits were made.

The unchanged criteria failed: 44 of 48 named rows had own-name support, two were
accepted as another name, and two returned OTHER. All 24 controls returned OTHER.
MERO and VOSEN each had 0 false accepts among 66 non-target rows, but the two wrong
named acceptances exceed the required zero. No diagnostic threshold lock was
created. These cohort counts are not a product false-alarm-rate measurement.

The separate 47,713,867-byte engineering package has SHA-256
`2bf2a519828fe1a33f750f557df0917615c1f8dbb33c26f6cb9f1e3c44cfa5b0`.
All 904 payload hashes were independently verified. It also preserves the exact
future exclusion union of 13,828 historical hashes and 179 new aliases, totaling
14,007. The diagnosis leaves the original R37 STOP unchanged and grants no formal
G1, optimizer training, deployment or SSC305 acceptance authority.
