# Acoustic evidence for the third G1 study

Scoring uses the same four sealed native returns, historical XLSR vocabulary and full eight canonical CTC strings as round two. The classifier receives a waveform, its emissions and the common open lexicon. It receives no prompt, ASR transcript, condition, voice or source identity.

Within the Mero family the scorer supplements exact canonical and boundary CTC ranks with a vowel-local /i/–/ɛ/ measurement. Within the Vosen family it compares /v/–/b/ at the name onset and /s/–/z/ using 25 ms spectra around the joint medial CTC emission. The two parameter files contain aggregate coefficients fit exclusively on the two spent 72-row calibration cohorts. The sibilant family also requires independent full-utterance support against the Mero family. Absolute canonical mass, canonical margin, registered open alternatives, prefix evidence, terminal deletion and the weakest aligned contrast constrain acceptance. The two family-specific cuts are selected jointly. A working point must produce zero incorrect named decisions across all calibration rows and positive coverage on both engines. The maximin criterion prioritizes the weaker engine, then total correct named coverage, then registered grid order.

The frozen verification reads the 2,420-entry historical PCM index, four initialization digests, anonymous WAVs and original native captures before unblinding. The 144-row blind evaluation reproduces the positive 72-row calibration and its canonical lock hash, requires different families and a new engine, and retains the eight class floors of 10/12 and 4/6 per engine and the two zero-error 132-trial target budgets.

The historical development report compares 96 named plus 48 open waveforms. Each evaluated voice, whole study cohort or engine is excluded from coefficient fitting and threshold choice. For v3 inner voice-held-out refits supply the threshold calibration features. A fold without a positive lock contributes no accepts. The observed 3, 3 and 5 held-out wrong named accepts under the three splits qualify these results as developmental comparisons. Only a prospectively frozen and independently rendered cohort can establish the G1 gate.

Use the normal entry point with the source/design raw hashes and fresh output directory.

    python automation/english_voxcpm_v7_evaluate.py acoustic-ipa --help

The private data can reproduce the aggregate coefficients and counts using fit_onset.py, fit_vowel.py and development.py. Run each with the original and second spent calibration directories. The parameter fit commands take a third, fresh output path. No additional neural inference is used.
