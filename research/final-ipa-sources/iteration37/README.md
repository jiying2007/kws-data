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
