# G1 second source registration

The two private, shuffled designs cover all twelve conditions once per voice. Calibration uses three new eSpeak NG formant definitions and three native Flite ClusterGen parameter databases for BDL, CLB and JMK. The 144-item blind design reserves six further eSpeak definitions and six built-in Piper LibriTTS-high speakers. Engine ancestry remains shared within each engine. All 18 first-study voice parents, including the unopened blind reserve, are excluded. The four ordinary sentences are new across both cohorts. The two partial families stop after the first consonant following the stressed name vowel.

The private historical PCM index combines the first 72-item calibration manifest, the 24 Stage A controls, the 12 original VoxCPM rows and the SHA-256 values stored under PCM keys in the 130 JSON files matched by `git grep -l '"pcm_sha256"' b10d4728bbd544bb3d2a496f3115a1e5c2376f5b -- '*.json'`. It contains 2,199 distinct identities. The renderer rejects a repeated PCM before sealing the manifest and disallows rerunning an existing output directory.

Run source integrity and split tests from the repository root.

```sh
python -m unittest discover -s research/final-ipa-sources -p 'test_*.py' -v
```

`batch.py register` writes exclusive private designs and an aggregate registration before synthesis. Commit the registration before running `batch.py render`. The registered Flite files and both Piper files belong under the private asset directory. A blind render also requires a positive calibration receipt and the canonical lock digest from the independently verified calibration evidence. The source registration, batch IDs and file hashes can be shared. The row maps, source receipts, audio and observations belong in the private archive.
