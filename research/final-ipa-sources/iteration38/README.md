# R38 actual scorer weight augmentation

Study: `r38-fixed-weight-augmentation-20261204`.

This experiment actually fitted and retained new dual-encoder scorer weights.
Its complete held-person development result failed the declared qualification
rule, so the original frozen R35 development scorer remains the incumbent.
There is no automatic promotion, formal G1 pass or SSC305 product acceptance.

## Timing and fixed scope

`development-registration.json` is a public summary written **after execution**.
The exact private plan, code and independent review were saved and independently
read back before fitting: plan SHA-256
`57312f057355dce037de33f0e474f00447ccb67d340ede92abbfdcd50708ee43`.
The private preregistration readback completed at `2026-12-04T06:15:35.995100Z`;
the sole fit attempt started at `2026-12-04T06:16:12.341606Z`.
This public summary is not a claim of prospective public Git registration.

The fixed input consists of all 909 historical development rows plus all 144
opened R36/R37 rows, totaling 1,053 rows and 60 canonical voice groups. The
original 54 groups include three synthetic eSpeak definitions; the total is not
a count of 60 independently verified people. The six new groups are canonical
VCTK people, each represented by 24 rows across both generator families and both
opened source rounds. Synthetic source-program intent supplies the development
labels. All 96 named rows and 48 controls remain included.

Six folds each hold one whole new person out: 909 original plus 120 other opened
rows train the scorer, and all 24 rows from that person form the held set. Both
generators stay together. The complete 144-row held set is covered exactly once.
Known unopened BLIND, G5 and future CAL identities are excluded from fitting;
unknown cross-corpus physical identity overlap remains unresolved.

The original fitting functions, ridge `0.025`, equal English/native kernel
weights and decision mixing `0.75` are fixed. MERO/VOSEN cutoffs remain `0.15`,
other named cutoffs remain `0`, and acceptance is strict `margin > cutoff`.
There is no threshold search, fitted feature normalization, row selection or new
source, observer or encoder call. Six held-person helper calls are followed by
two equivalent full-data exports: eight helper invocations, seven conceptual
fits and one final 1,053-row checkpoint. The checkpoint is retained even when
development qualification fails.

## Actual result

`development-result.json` records the completed 24.67-second attempt. All eight
helpers attempted, returned and completed once. The new checkpoint is
15,479,435 bytes, SHA-256
`9014118b7892cbcce6435130add676e23ab7f005ad3860ec13b840a8720e18f4`.
Its maximum primal/dual score difference is `4.2743586448068527e-14`.

| Complete held-person metric | R38 candidate | Frozen R35 baseline |
|---|---:|---:|
| Named own support | 90/96 | 91/96 |
| Wrong named acceptances | 3 | 3 |
| Controls rejected | 48/48 | 48/48 |
| MERO own support | 11/12 | 12/12 |
| VOSEN own support | 10/12 | 10/12 |
| VOZEN own support | 9/12 | 9/12 |
| MERO false accepts | 0/132 | 0/132 |
| VOSEN false accepts | 0/132 | 0/132 |

Qualification requires every fixed gate and a strict improvement. It failed:
wrong named acceptances remain above zero, VOZEN misses the 10/12 overall and
4/6 per-engine floors, and MERO support regresses. None of the eight own supports
improves and wrong named acceptances do not decrease. Target 0/132 counts do not
override these failures or establish product false-alarm performance.

The already opened ARU12 panel is report-only. Both models retain 8/8 named own
support and 4/4 rejected controls, totaling 12/12. Those rows enter neither
fitting nor qualification, and the result supplies no fresh blind evidence.

## Preserved evidence

| Private package | Bytes | Payloads | SHA-256 |
|---|---:|---:|---|
| Complete opened development inputs | 43,701,567 | 15 | `acfdea2159f06ec817f7eedc770105def086922ce12af9741aef3a3fe14a58f1` |
| Pre-execution plan, code and review | 30,594 | 8 | `d0ed22bf7c02493c0410274b9f4174cd93003a3fb36b0472a40050fa6dcacec0` |
| Actual fit, raw returns and checkpoint | 31,802,587 | 63 | `1f26c3c75eff0d59e5968246531cb5658f2c3ea85e0aa9de02de0a53aae98fa3` |

Every package was independently downloaded and every payload hash verified.
Independent result readback SHA-256 is
`f4eaa0e138f47c20fd63f7bbfbfa291daa046e0402951d310851ef35c3dd1794`.
All 46 plan dependencies and 8,221 original evidence files remain unchanged.
The original R36 and R37 formal stops remain terminal, with no new BLIND audio.

The checkpoint is a development scorer readout, not the proposed
43,876-parameter SSC305 product model. This experiment grants no formal product
training, INT8 deployment, real-user performance or hardware acceptance claim.
