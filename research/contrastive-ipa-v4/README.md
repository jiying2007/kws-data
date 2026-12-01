# Fourth-round synthetic pronunciation qualification

The command `python automation/english_voxcpm_v7_evaluate.py contrastive-ipa --help` exposes the calibration and independent blind evaluator. The input contains four native observer directories, native per-utterance receipts and matching PCM. All eight names are scored for every utterance. The acoustic scorer consumes only the waveform and native phone emissions. Input identity, synthesis settings, expected name and engine are excluded from the decision. Qwen, Whisper and Parakeet are retained as independent transcript observations.

The scorer combines full-phrase constrained alignment, named versus open or partial continuations, waveform-conditioned English phoneme emissions and localized consonant and vowel contrasts. Competing hypotheses, acoustic disagreement and low evidence reduce the named confidence. The registered finite grid sets one margin per predicted class. Since each row predicts at most one class before the margin is applied, the first zero-error cut in each class maximizes correct support for every engine simultaneously and breaks ties by grid order.

## Development and prospective evaluation

Model development used three previously consumed calibration cohorts (216 clips) and 3,420 newly synthesized development clips across 18 previously exposed voice families from eSpeak-NG and Flite. There were 38 scripted conditions and five native speed settings per voice. A prespecified speed slice of 684 received independently measured XLSR emissions. Synthesis phoneme timings are training annotations. The historical batches were available for model selection. development-validation.json records the exploratory grouped results with all neural and local coefficients refit without the held-out engine or cohort.

| Held-out unit | V2 correct / wrong named | V3 correct / wrong named | V4 correct / wrong named | V4 open errors |
|---|---:|---:|---:|---:|
| Entire engine | 15 / 5 | 49 / 8 | 84 / 6 | 0 / 72 |
| Entire historical cohort | 12 / 2 | 27 / 2 | 99 / 6 | 0 / 72 |

Each comparison covered 144 named and 72 open controls. With an entire engine withheld V4 admitted two incorrect VOSENs and zero incorrect MEROs. The three-cohort test admitted one incorrect instance of each target. All six wrong named accepts in both experiments occurred on Flite. In the held-out eSpeak experiment VOSEN had zero correct accepts. Exact per-class and engine denominators are available in the grouped validation file.

The fixed challenge decision uses the historical third calibration cohort and 288 native receipts. Correct named accepts were 24/24 on eSpeak and 18/24 on Flite. The eight named groups received zero additional margin above the scorer's fixed internal evidence requirement. The raw lock SHA-256 is `bdd31dcaed040d452748db2aa52ef7957f1990f503ba793ef9ab3345b3088003`. Its scorer identity is `aa7e8444f04fa97ec97a6f3c462ee356a6c1ffb971b55e7e54dc329cf09caa49`. These thresholds govern the separately registered one-use Kokoro development challenge. The formal synthetic gate additionally requires fresh, preregistered 72-calibration and 144-blind cohorts, the registered source history, eight-class coverage, per-engine coverage and zero false accepts for both target tracks. Human evaluation and keyword model training remain contingent on their own gates.
