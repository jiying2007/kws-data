# Segmental pronunciation verifier for the independent B study

The public candidate is B58. The 19-file freeze is commit `660f162f684ae7103149b6ddbed74b12c845df60`. Run `python automation/english_voxcpm_v7_evaluate.py segmental-ipa --help` for the formal evaluator. Its source-registration schema is `kws-g1-source-registration-v4b`.

All eight full phrase hypotheses compete on each utterance. One phone model learns waveform and native XLSR features from source-aligned speech. A second temporal CTC model compares complete names, known open sequences, and names missing their prefix or terminal phone. Local evidence measures five vowel and consonant contrasts, including relative formants and onset acoustics. To accept either target, the three name decisions must also agree. Scoring consumes the waveform, original phoneme emissions, native vocabulary and the shared open lexicon. The evaluator checks all four registered model identities and native receipts.

## Development evidence

The development pool comprised the three earlier 72-row scorer calibration cohorts, 684 independently observed clips from the 3,420-clip synthetic development source, 304 additional neural speech clips, and 256 ordinary minimal-pair clips. The latter 256 supply segment supervision. All base models and learned coefficients in each external-engine assessment excluded the complete tested engine. The 38-script development grammar supplied 30 shared open competitors across the new synthetic controls. Historical cohorts retained their own registered grammar.

| Held engine | Correct names | Wrong names | Open controls named | Incorrect MERO | Incorrect VOSEN |
|---|---:|---:|---:|---:|---:|
| eSpeak-NG | 19/72 | 1 | 0/36 | 0/99 | 0/99 |
| Flite | 39/72 | 7 | 0/36 | 0/99 | 2/99 |
| Kokoro development voices | 58/64 | 2 | 0/240 | 0/296 | 0/296 |

The strongest remaining target confusion was VOZEN accepted as VOSEN on two Flite examples. The eSpeak-NG fold accepted no VOSEN. The 304-row Kokoro development set was wholly withheld from base fitting in its test fold and was available during method selection. It has four development styles. The preceding 72-row Kokoro A panel was kept out of all B training and selection.

The table uses cuts fit against all other-engine development examples. Five balanced 72-row calibration rehearsals used three voices per engine and one example per registered condition per voice. They yielded 34–44 correct named accepts on eSpeak-NG, 40–42 on Flite and 61 on the new Kokoro pool. They reused the same test items. Class counts, target errors, open errors and total abstentions are included in `development-validation.json`.

The ESPnet development challenge uses one preregistered, unseen engine panel of 36. Its committed working point came from the previously consumed third calibration batch, using all 72 waveforms and 288 original native receipts. It accepted 42 of 48 names correctly, including 23/24 on eSpeak-NG and 19/24 on Flite, without an incorrect name. The class margin cuts were 3 for VOSEN, 1.5 for BOSEN_S, and −100 for the other six names. The full-utterance, open-set and target agreement requirements are separately active for every decision.

The immutable working-point file is `development-challenge-lock.json`, SHA-256 `dc4e877d4e996bf71be82d7d66c87b9112302ae787f6ad24618d4b67dd5bbfc2`. The composite scorer SHA-256 is `1df69cde8e5921c865655b719e16490db43f4622a812c459b38bb56e1ae88a7b`. The separate formal study has its own fresh 72-row calibration and 144-row blind. Formal source validation checks that the complete 6,942-PCM history equals the committed 6,906-PCM prefix plus precisely the 36 anonymously registered development challenge PCMs.
