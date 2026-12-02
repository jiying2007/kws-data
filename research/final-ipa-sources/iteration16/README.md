# R16: repair the native source frontend; retain the frozen R13 G1

R15 remains a failed formal calibration: 72 native first returns, 288 sealed observer receipts,
Amphion support 0 and eSpeak support 20. There were 6,656,000,000 zero-false-accept
threshold combinations, but worst-engine support was zero, so no threshold lock was issued.
No R15 blind waveform was generated.

The failure exposed a deterministic source interface defect. The adapter used integer IDs
from `symbols.dict` directly, while the checkpoint's official `phoneIDCollation` constructs
a different model table and adds BOS/EOS. Every phone ID in all 36 saved Amphion requests
was therefore wrong. For example, old h=26 selected the model's eɪ row, and old eɪ=23
selected dʒ. The raw 24-kHz native waveform-to-16-kHz PCM conversion matched exactly
for all 36 rows. Saved multilingual and English CTC evidence corroborates the wrong effective
sequences; no new waveform was used to diagnose or select the repair.

## What changes

`source/native.py` now follows the official sorted symbol table plus pad/bos/eos, adds
BOS/EOS and then blank zero. It transparently restores `_` word boundaries from the
existing explicit IPA words; removing boundaries reproduces every original target phone
token. The lexicon bytes are unchanged. Every raw dictionary symbol and all 26 role/phone
programs match the original upstream class/function bodies. All nine Amphion and six Piper
speaker IDs match their actual checkpoint embedding rows; the two roles have no identity overlap.

The same three Amphion calibration families remain in calibration and are explicitly disclosed
as previously exposed families. eSpeak uses the previously unused native definitions mike2,
steph2 and edward2. These are artificial parameter profiles with disclosed relations to earlier
definitions; edward2 shares Edward's formants and changes the Klatt setting from 5 to 6.
The runtime sets supported controls explicitly and checks all seven native values as
165/100/50/50/0/0/0. No independent-human-family or naturalness claim is made.

The original twelve blind identities remain unrendered and retain their blind roles. A new
private enrollment key, IDs and seeds will be prepared only after this candidate reaches main.
The source registration will then be published separately before any new formal PCM is rendered.

## What remains fixed

- R13 model: `06596f472ade5eef9527e7335558fe9d3116b435e873b136fd103997d3e7e916`.
- Original four-observer worker: `e2b7ec0e5524d5e5dba21062f422f0c97140964808c30085d5f52b1611cb6382`.
- All verifier/scoring Python bytes and the original finite 20-cut calibration algorithm.
- Blind gate: each name at least 10/12, each engine at least 4/6, zero false accepts out of
  the 132 non-target rows for every name. No development-96 prerequisite is added.

Only three protocol fields change: the source implementation digest, source asset digests
and source parent roster. The updated intake changes only its exact protocol literal and
retains cold replay and the same R13 admission schema.

## Frozen registration inputs

| Input | SHA-256 |
|---|---|
| Corrected source implementation | `0fe6fdd482e8b5ae5df151e2393a27172c7f404093169ecf09ae1e2aa6ebe0dc` |
| Source-repair protocol | `bc87af0c0ae659ee93b7a41842708d633d33552f3e6e9df41fbd9a693d9d95f7` |
| Complete 10,706-item exclusion history | `98031db742cdfa8841339d10290c1f37ff1a6f322dec84347042a7333ac2d885` |
| Matching intake entry | `e1e2e6511bcc6ea4675b8b767479da4efce02bdae4cfd14439e22440a47c6997` |

The history is the exact union of the frozen 10,586 entries and all 120 new canonical/float32
alias hashes from R15. The R15 history, source, candidate, private batch, failure and evidence
remain unchanged. All first returns and failed attempts remain retained; no sample replacement,
silence padding, threshold relaxation or post-generation scorer change is authorized.

The no-wave checks and independent review authorize publication of this candidate only.
They are not an acoustic pass, a formal G1 pass, G2 authority, training authority or release approval.
Runtime layout is documented by the source files and retained R13 restoration package; the
new entry is `formal16/source_driver.py` with `seven/source/next/ready16/source.py`,
`history-10706.json` and a separate `study16` directory. The original immutable main checks,
first-return guards, public passing-calibration commitment and exact threshold lock are mandatory.
