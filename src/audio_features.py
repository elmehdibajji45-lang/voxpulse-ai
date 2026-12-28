"""Fast, deterministic acoustic & vocal biomarker extraction (NumPy + SciPy + SoundFile)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import resample_poly

from src.config import N_MFCC, SAMPLE_RATE, TARGET_DURATION_SEC


def load_audio(
    source: str | Path | bytes | io.BytesIO,
    sr: int = SAMPLE_RATE,
    duration: float = TARGET_DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Load an audio file, convert to mono, resample, normalize, and pad/trim."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)

    y, orig_sr = sf.read(source, dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    if orig_sr != sr and len(y) > 0:
        from math import gcd

        g = gcd(orig_sr, sr)
        y = resample_poly(y, sr // g, orig_sr // g).astype(np.float32)

    # Trim leading/trailing silence (< 2% peak)
    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak > 1e-6:
        active = np.where(np.abs(y) > 0.02 * peak)[0]
        if len(active) > 0:
            y = y[active[0] : active[-1] + 1]

    target_len = int(sr * duration)
    if len(y) == 0:
        y = np.zeros(target_len, dtype=np.float32)
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]

    peak = float(np.max(np.abs(y)))
    if peak > 1e-8:
        y = y / peak

    return y.astype(np.float32), sr


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    """Build a standard Mel-frequency filterbank matrix."""
    low_mel = 0.0
    high_mel = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            fbank[m - 1, f_left:f_center] = (np.arange(f_left, f_center) - f_left) / (f_center - f_left)
        if f_right > f_center:
            fbank[m - 1, f_center:f_right] = (f_right - np.arange(f_center, f_right)) / (f_right - f_center)
    return fbank


def _frame_signal(y: np.ndarray, frame_length: int = 1024, hop_length: int = 512) -> np.ndarray:
    """Slice 1D signal into overlapping Hann-windowed frames."""
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))
    n_frames = 1 + (len(y) - frame_length) // hop_length
    indices = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    window = np.hanning(frame_length).astype(np.float32)
    return y[indices] * window[None, :]


def _estimate_f0_autocorr(frames: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 400.0) -> tuple[np.ndarray, float]:
    """Estimate frame-level fundamental frequency F0 and Harmonic-to-Noise Ratio (HNR) via autocorrelation."""
    min_lag = max(1, int(sr / fmax))
    max_lag = min(frames.shape[1] - 1, int(sr / fmin))

    f0_vals = []
    hnr_vals = []
    for frame in frames:
        energy = float(np.sum(frame**2))
        if energy < 1e-6:
            continue
        acf = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        acf_norm = acf / (acf[0] + 1e-10)
        search = acf_norm[min_lag:max_lag]
        if len(search) == 0:
            continue
        best_idx = int(np.argmax(search))
        peak_r = float(np.clip(search[best_idx], 0.01, 0.995))
        if peak_r > 0.30:
            lag = min_lag + best_idx
            f0_vals.append(sr / lag)
            hnr_vals.append(10.0 * np.log10(peak_r / (1.0 - peak_r)))

    f0_arr = np.array(f0_vals, dtype=np.float32)
    hnr_db = float(np.mean(hnr_vals)) if hnr_vals else 0.0
    return f0_arr, hnr_db


def extract_features_from_array(y: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Extract clinical vocal biomarker features from a normalized audio waveform."""
    features: dict[str, float] = {}
    n_fft = 1024
    hop_length = 512

    frames = _frame_signal(y, frame_length=n_fft, hop_length=hop_length)
    mag_spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1))
    power_spec = (mag_spec**2) / n_fft
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # 1. MFCCs (spectral envelope / vocal tract shape)
    fbank = _mel_filterbank(sr, n_fft, n_mels=40)
    mel_energies = np.dot(power_spec, fbank.T)
    log_mel = np.log(mel_energies + 1e-10)
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    for idx in range(N_MFCC):
        features[f"mfcc_{idx + 1}_mean"] = float(np.mean(mfccs[:, idx]))
        features[f"mfcc_{idx + 1}_std"] = float(np.std(mfccs[:, idx]))

    # 2. Spectral characteristics
    mag_sum = np.sum(mag_spec, axis=1) + 1e-10
    centroid = np.sum(mag_spec * freqs[None, :], axis=1) / mag_sum
    bandwidth = np.sqrt(np.sum(mag_spec * ((freqs[None, :] - centroid[:, None]) ** 2), axis=1) / mag_sum)

    cum_energy = np.cumsum(power_spec, axis=1)
    rolloff_thresh = 0.85 * cum_energy[:, -1][:, None]
    rolloff_idx = np.argmax(cum_energy >= rolloff_thresh, axis=1)
    rolloff = freqs[rolloff_idx]

    # ZCR and RMS
    zcr = np.mean(np.abs(np.diff(np.signbit(frames).astype(np.int8), axis=1)), axis=1)
    rms = np.sqrt(np.mean(frames**2, axis=1))

    for name, arr in [
        ("spectral_centroid", centroid),
        ("spectral_bandwidth", bandwidth),
        ("spectral_rolloff", rolloff),
        ("zcr", zcr),
        ("rms_energy", rms),
    ]:
        features[f"{name}_mean"] = float(np.mean(arr))
        features[f"{name}_std"] = float(np.std(arr))

    # 3. Pitch (F0), Jitter, Shimmer & HNR
    f0_voiced, hnr_db = _estimate_f0_autocorr(frames, sr)
    if len(f0_voiced) > 0:
        features["f0_mean"] = float(np.mean(f0_voiced))
        features["f0_std"] = float(np.std(f0_voiced))
        features["f0_min"] = float(np.min(f0_voiced))
        features["f0_max"] = float(np.max(f0_voiced))
    else:
        features["f0_mean"] = 0.0
        features["f0_std"] = 0.0
        features["f0_min"] = 0.0
        features["f0_max"] = 0.0

    if len(f0_voiced) > 2:
        periods = 1.0 / f0_voiced
        jitter_rel = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-8))
    else:
        jitter_rel = 0.0

    active_rms = rms[rms > np.percentile(rms, 20)]
    if len(active_rms) > 2:
        shimmer_rel = float(np.mean(np.abs(np.diff(active_rms))) / (np.mean(active_rms) + 1e-8))
    else:
        shimmer_rel = 0.0

    features["jitter_rel"] = jitter_rel
    features["shimmer_rel"] = shimmer_rel
    features["hnr_db"] = hnr_db

    return features


def extract_features_from_file(
    source: str | Path | bytes | io.BytesIO,
    sr: int = SAMPLE_RATE,
) -> tuple[dict[str, float], np.ndarray, int]:
    """Load audio and return (features_dict, waveform, sample_rate)."""
    y, loaded_sr = load_audio(source, sr=sr)
    feats = extract_features_from_array(y, sr=loaded_sr)
    return feats, y, loaded_sr
