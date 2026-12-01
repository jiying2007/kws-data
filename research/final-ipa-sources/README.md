# V7 final IPA source registration

The G1 calibration cohort uses three eSpeak NG native formant voices and three CMU Flite ClusterGen voice models. The 72 original mono waveforms returned on the first attempt, with 72 unique PCM identities. The blind cohort reserves six other eSpeak variants and six Piper conditional speaker IDs from one LibriTTS-high model. Its SHA-256 commitment was recorded before calibration rendering. The standalone Coqui VITS VCTK model family is reserved for a later KWS lock; its 12 unused voice parents and usage terms still require G5 enrollment.

The source register distinguishes engine family, voice configuration or conditional ID, source parent and clone reference. The nine eSpeak profiles are parameter definitions operating on the same US English rules. The Flite AWB, RMS and SLT databases use individual acoustic parameter models trained from CMU ARCTIC sources. Upstream registration binds each to `cg_synth` and its own CG database. The renderer verifies those symbols and excludes recorded-unit libraries. Piper uses only its built-in speaker IDs. This protocol imports zero source recordings, separate speaker embeddings or human listening judgments. The source and license references in `inventory.json` apply to the exact assets listed there.

`cells.json` specifies instructions in observer IPA, eSpeak, Flite and Piper encodings. Each role has its own ordinary sentences. The partial cell alternates the two families and ends after the first stressed name vowel. No audio-generation instruction serves as an acoustic label.

Run the metadata audit from the repository root.

```sh
python3 research/final-ipa-sources/verify.py
python3 -m unittest discover -s research/final-ipa-sources -p 'test_*.py'
```

For a new registered cohort, `enroll.py` takes the role, production registry, canonical scorer and worker SHA-256 digests, and a fresh private design path. Validate both designs through the production evaluator and record their raw file hashes before synthesis. `render.py` takes that private design path, its committed digest and a fresh exclusive output directory. The blind renderer also requires the pinned local Piper assets. Use the frozen calibration lock before rendering the blind split. The original batch is single-use. The private design, named per-item generation receipts, PCM, native outputs and row-level results remain off GitHub. Only the anonymous WAV directory and manifest enter observer mounts.

The source commitment is independent of the acoustic result. `registration.json` records the two planned denominators and the physically generated calibration manifest. Scorer support and training authority need the downstream native receipts and gate decision.
