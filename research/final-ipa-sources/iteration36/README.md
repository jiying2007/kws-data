# R36 prospective qualification of frozen R35

Study: `r36-g1-fixed-r35-20261204`.

`registration.json` commits the complete private study before any new source
audio or model inference. The private protocol fixes the candidate, all source
and observer implementations, model assets, runtime identities, history
exclusions, and both role designs. Raw audio, source programs, parent identities,
seeds, anonymous row IDs, transcripts and private diagnostics stay private.

The candidate preserves the original R35 freeze
`4d726f47644ea36e86e4cd6f38b408121c923717e3713942eca7579ff888f008`
and all eleven original components. MERO/VOSEN cuts remain `0.15`, all other named
cuts remain `0`, and acceptance remains strict `margin > cutoff`. No fitting is
authorized by this study.

## Execution and acceptance

The predeclared design contains 72 calibration rows and 144 blind rows, with
twelve conditions per whole source parent, two balanced released engine families
per role, eighteen distinct canonical VCTK parents, and one blind family absent
from this calibration. These parents were reserved for formal intake; the prior
development-screen restriction on unreserved voices does not release or consume
the separate G5 reserve.

Calibration qualifies the fixed cuts: all 72 rows and 288 original observer
returns are required, with zero wrong named acceptances and correct own-name
support in both engines. Only a passing calibration and threshold-lock commitment
on main may release blind synthesis.

Blind qualification retains the original G1 floors: each of eight names at least
10/12, each engine at least 4/6 per name, and MERO/VOSEN false accepts each 0/132.
All 144 rows and 576 original observer returns remain in the planned denominator.
Empty ASR strings are preserved as diagnostic returns; missing or failed returns
prevent admission. ASR consensus is not treated as truth. The unchanged frozen
R35 acoustic readout supplies the decisions.

Registration, passing calibration and blind-result publication require distinct
ordered commits. Source, observer and scorer attempts retain their first-return
bytes and failures. Cold encoder/readout replay and byte-identical gate readback
are required before intake. Execution and verification code is reviewed in
[kws-pipeline #899](https://github.com/jiying2007/kws-pipeline/pull/899).

## Limits and current status

This registration contains no execution result and grants no training authority.
Historical R35 development results retain their original status. Freshness is
verified against known VCTK identities and prior waveform hashes; physical-person
overlap between earlier ARU donors and VCTK is unknown. Released engine families
may share VITS ancestry, and the held engine rule is relative to this calibration.

Even a passing synthetic G1 would not establish dual KWS training completion,
real-user or far-field performance, INT8 parity, or SSC305 product acceptance.

## Actual execution: stopped before readout

`execution.json` records the single registered attempt. All 72 source WAVs and
288 original observer returns were retained and independently read back. Empty
returns remain in the full denominator: Qwen 0, Whisper 0, Parakeet 3 and phoneme 2.
The English encoder completed 72 rows. The native encoder returned 9 rows and
stopped on the ninth: maximum absolute logit difference `0.0010156631469726562`
exceeded the frozen `0.001` limit. Its mean difference remained within the original
bound and argmax agreement was 1.0; neither fact authorizes relaxing the limit.
No readout or blind call was made, and calibration accuracy remains unevaluated.

The complete stopped study is preserved in a private 367,297,141-byte package,
SHA-256 `658865448fc60c98a5a0b27dd6eba0945afd43f54de299e00076ee1e6131e799`.
All 3,666 payloads were independently downloaded and verified. The original
failure and first-return counters remain unchanged.

`numerical-repair.json` describes separate, predeclared engineering diagnostics.
Keeping weights, original encoder functions, preprocessing and inputs unchanged,
matching the original observer's four intra-op threads produced byte-identical
logits for the failing example and then for every one of the original 72 inputs.
These 73 additional encoder calls had no source generation, readout, labels or
formal gate authority. They do not turn R36 into a passing study.
