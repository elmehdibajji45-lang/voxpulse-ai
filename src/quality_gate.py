"""Audio Quality Gate: SNR (via spectral tonality), clipping, and voice activity validation."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.config import MAX_CLIPPING_RATIO, MIN_ACTIVE_VOICE_RATIO, MIN_SNR_DB


def evaluate_audio_quality(y: np.ndarray, sr: int) -> dict[str, Any]:
    """Check whether a raw audio waveform meets clinical screening quality standards."""
    if len(y) == 0 or float(np.max(np.abs(y))) < 1e-5:
        return {
            "passed": False,
            "snr_db": 0.0,
            "clipping_pct": 0.0,
            "active_ratio": 0.0,
            "reasons": ["Audio buffer is empty or silent."],
        }

    abs_y = np.abs(y)
    clipping_ratio = float(np.mean(abs_y >= 0.995))

    # Frame-level RMS energy (25ms frames)
    frame_len = max(256, int(0.025 * sr))
    n_frames = max(1, len(y) // frame_len)
    frames = y[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    active_ratio = float(np.mean(frame_rms > 0.03))

    # Spectral flatness (Wiener entropy): pure noise ~ 1.0, harmonic voice << 0.3
    mag = np.abs(np.fft.rfft(frames, axis=1)) + 1e-10
    power = mag**2
    geo_mean = np.exp(np.mean(np.log(power), axis=1))
    arith_mean = np.mean(power, axis=1) + 1e-10
    flatness = float(np.median(geo_mean / arith_mean))
    snr_db = float(np.clip(-10.0 * np.log10(flatness + 1e-6), 0.0, 45.0))

    reasons: list[str] = []
    if snr_db < MIN_SNR_DB:
        reasons.append(f"High background noise / low harmonicity (SNR = {snr_db:.1f} dB < {MIN_SNR_DB:.1f} dB).")
    if clipping_ratio > MAX_CLIPPING_RATIO:
        reasons.append(f"Audio clipping detected ({clipping_ratio * 100:.1f}% saturated samples).")
    if active_ratio < MIN_ACTIVE_VOICE_RATIO:
        reasons.append(f"Insufficient vocal activity ({active_ratio * 100:.1f}% active frames).")

    return {
        "passed": len(reasons) == 0,
        "snr_db": round(snr_db, 2),
        "clipping_pct": round(clipping_ratio * 100.0, 2),
        "active_ratio": round(active_ratio * 100.0, 1),
        "reasons": reasons,
    }
