# Aligned pronunciation scorer

This registered research scorer reads four sealed observations per waveform. It uses the frozen XLSR frame scores for all acoustic decisions. Text decoders contribute independent capture receipts and diagnostic transcripts. The original 72-item calibration stop can still be reproduced with the historical final-ipa command.

The eight canonical strings retain the full Hey prefix. The CTC forward algorithm sums every permitted tokenization and frame alignment, treating different raw token IDs separately until collapse. English tense /i/ and /iː/ share a representation; /ɛ/ remains distinct. One minus the sum of the eight canonical probabilities gives the other-sequence mass. The name localization score marginalizes the canonical and vowel-only prefix paths. A separate canonical-full-phrase competition and an independent measurement of raw /h/ and vowel probability on the best canonically aligned frames guard against accepting the vowel cue alone.

A Viterbi alignment supplies the first and last name frames and the peak raw token posterior at each registered phone. Each critical position is also compared against its single-phone replacement, including unlisted counterfactuals. All scores come from the same XLSR output. Forced alignments do not constitute a second acoustic witness. Open-set speech requires an independently free-decoded registered open phrase with adequate frame posterior. Missing or conflicting evidence gives UNKNOWN.

The finite grid combines whole-utterance and per-frame evidence, local coverage and total odds. Its 405 shared settings apply to all eight classes and all voices. Fit maximizes minimum engine coverage over settings with zero wrong named acceptances. The first registered setting wins a tie. A zero best minimum stops calibration. Blind acceptance still requires at least 10 of 12 own-class supports for each of eight classes, at least 4 of 6 per engine and zero target accepts among each target's 132 nontargets. Coverage on the spent development batch was used during implementation and cannot establish generalization.

Use the production command with the registered source and raw SHA-256, private design and its raw SHA-256, historical development manifest, sealed run and a fresh output directory.

```sh
python automation/english_voxcpm_v7_evaluate.py aligned-ipa --help
```

The blind command additionally requires the frozen lock digest and original calibration run for offline verification. Raw rows, posterior arrays and scores are restricted evidence. Public summaries contain aggregate counts and commitments.
