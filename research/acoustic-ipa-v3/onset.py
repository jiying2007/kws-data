"""Local /v/ versus /b/ evidence at a jointly located name onset (16 kHz mono)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v2_onset_alignment", HERE.parent / "aligned-ipa-v2/scoring.py")
aligned = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aligned)
WORDS = ("VOSEN", "BOSEN_S", "VOZEN", "BOSEN_Z")
FEATURES = (
    "low_power_relative_to_next_vowel", "closure_depth", "power_range", "high_low_band_ratio",
    "high_low_ratio_relative_to_next_vowel", "flatness_change", "zero_crossing_change",
    "weak_periodicity", "periodicity_change", "upper_band_flux", "upper_band_burst",
    "upper_band_level_change", "mid_band_level_change", "onset_to_vowel_seconds", "xlsr_v_minus_b",
)


def acoustic_features(pcm, lp, labels):
    if len(lp) < 2 or len(pcm) < 320:
        return None
    anchors = []
    start = len(aligned.P["prefix"])
    for word in WORDS:
        path = aligned.path_score(lp, labels, aligned.P["phones"][word], trace=True)
        onset = [t for a, b, t, _ in path if a <= start < b]
        vowel = [t for a, b, t, _ in path if a <= start + 1 < b]
        if onset and vowel:
            anchors.append((np.median(onset), np.median(vowel)))
    if not anchors:
        return None
    # XLSR receptive field 400 samples, hop 320 samples.
    onset, vowel = .0125 + .020 * np.median(anchors, axis=0)
    x = np.asarray(pcm, dtype=np.float64)
    amplitude = np.max(np.abs(x))
    if amplitude == 0:
        return None
    x = x / amplitude
    positions = np.arange(0, len(x), 64)
    indices = positions[:, None] + np.arange(-160, 160)
    frames = np.where((indices >= 0) & (indices < len(x)), x[np.clip(indices, 0, len(x)-1)], 0.)
    tapered = frames * np.hanning(320)
    spectrum = abs(np.fft.rfft(tapered, n=512))**2
    hz = np.fft.rfftfreq(512, 1 / 16000)
    bands = ((60,500), (500,1500), (1500,3000), (3000,7600))
    energies = np.column_stack([spectrum[:, (hz >= lo) & (hz < hi)].mean(axis=1) for lo,hi in bands])
    energies = np.log(np.maximum(1e-10, energies))
    power = np.log(np.maximum(1e-10, np.mean(frames**2, axis=1)))
    band_ratio = (energies[:,2:] - energies[:,:1]).mean(axis=1)
    crossings = np.diff(np.signbit(frames), axis=1).mean(axis=1)
    high = spectrum[:, (hz >= 1500) & (hz < 7000)]
    flatness = np.log(np.maximum(1e-9, high)).mean(axis=1) - np.log(np.maximum(1e-9, high.mean(axis=1)))
    autocorr = np.fft.irfft(abs(np.fft.rfft(tapered, n=640))**2, n=640)
    periodicity = autocorr[:,32:150].max(axis=1) / np.maximum(1e-9, autocorr[:,0])
    flux = np.diff(energies[:,2:].mean(axis=1), prepend=energies[0,2:].mean())
    time = positions / 16000
    near = abs(time - onset) <= .055
    context = ((time > onset-.115) & (time < onset-.055)) | ((time >= onset+.045) & (time < onset+.120))
    reference = abs(time - vowel) < .050

    def q(feature, mask, probability):
        if not np.any(mask):
            return np.median(feature)
        return np.quantile(feature[mask], probability)

    center = abs(.0125 + np.arange(len(lp))*.020 - onset) < .075
    v_id, b_id = labels.index("v"), labels.index("b")
    ratio = logsumexp(lp[center,v_id]) - logsumexp(lp[center,b_id])
    return np.array([
        q(power,near,.15)-q(power,reference,.75), q(power,near,.05)-q(power,context,.80),
        q(power,near,.80)-q(power,near,.10), q(band_ratio,near,.60),
        q(band_ratio,near,.90)-q(band_ratio,reference,.50), q(flatness,near,.75)-q(flatness,reference,.50),
        q(crossings,near,.75)-q(crossings,reference,.50), q(periodicity,near,.20),
        q(periodicity,near,.75)-q(periodicity,reference,.75), q(flux,near,.90),
        q(flux,near,.97)-q(flux,near,.50), q(energies[:,3],near,.50)-q(energies[:,3],reference,.50),
        q(energies[:,1],near,.30)-q(energies[:,1],reference,.75), np.clip(vowel-onset,-.2,.3),
        np.clip(ratio,-15,15),
    ])


def score(pcm, lp, labels):
    """Positive scores favor /v/. Missing local evidence contributes zero."""
    value = acoustic_features(pcm, lp, labels)
    if value is None:
        return 0.
    params = json.loads((HERE / "onset-parameters.json").read_bytes())
    if tuple(params["features"]) != FEATURES:
        raise ValueError("native onset feature order")
    return float(((value - params["mean"]) / params["std"]) @ params["weights"])
