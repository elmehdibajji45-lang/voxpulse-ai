"""Domain-Shift & Noise Robustness Stress-Test for VoxPulse AI."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import accuracy_score, roc_auc_score

from src.audio_features import extract_features_from_array, load_audio
from src.config import (
    BENCHMARKS_DIR,
    CLINICAL_THRESHOLD,
    MODEL_ARTIFACT_PATH,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SAMPLE_RATE,
)
from src.predict import load_model_bundle
from src.quality_gate import evaluate_audio_quality


def _apply_bandpass_mic_filter(y: np.ndarray, sr: int, lowcut: float = 300.0, highcut: float = 3400.0) -> np.ndarray:
    """Simulate laptop/telephone microphone bandwidth limitation (300-3400 Hz)."""
    sos = butter(4, [lowcut, highcut], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _add_noise_at_snr(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian background noise at a target Signal-to-Noise Ratio (dB)."""
    sig_power = float(np.mean(y**2)) + 1e-10
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(y)).astype(np.float32)
    noisy = y + noise
    peak = float(np.max(np.abs(noisy)))
    if peak > 1e-8:
        noisy = noisy / peak
    return noisy


def run_stress_test(snr_levels: list[float] | None = None) -> dict[str, list]:
    """Evaluate model degradation across SNR levels with and without the Audio Quality Gate."""
    if snr_levels is None:
        snr_levels = [20.0, 15.0, 10.0, 5.0]

    bundle = load_model_bundle(MODEL_ARTIFACT_PATH)
    pipeline = bundle["pipeline"]
    feature_names = bundle["feature_names"]
    rng = np.random.default_rng(42)

    test_files: list[tuple[Path, int]] = []
    for folder, label in [("healthy", 0), ("pathology", 1)]:
        files = sorted((RAW_DATA_DIR / folder).glob("*.wav"))[:15]
        test_files.extend((f, label) for f in files)

    if not test_files:
        raise FileNotFoundError("No .wav files found in data/raw/{healthy,pathology} for stress-testing.")

    results = []
    for snr in snr_levels:
        y_true, probs, gate_passed = [], [], []
        for wav_path, label in test_files:
            y, sr = load_audio(wav_path, sr=SAMPLE_RATE)
            y_degraded = _add_noise_at_snr(_apply_bandpass_mic_filter(y, sr), snr_db=snr, rng=rng)
            qg = evaluate_audio_quality(y_degraded, sr)
            feats = extract_features_from_array(y_degraded, sr=sr)
            X_in = pd.DataFrame([[feats[k] for k in feature_names]], columns=feature_names)
            prob = float(pipeline.predict_proba(X_in)[0, 1])

            y_true.append(label)
            probs.append(prob)
            gate_passed.append(qg["passed"])

        y_true_arr = np.array(y_true)
        probs_arr = np.array(probs)
        preds_arr = (probs_arr >= CLINICAL_THRESHOLD).astype(int)
        gate_arr = np.array(gate_passed, dtype=bool)

        acc_no_gate = float(accuracy_score(y_true_arr, preds_arr))
        auc_no_gate = float(roc_auc_score(y_true_arr, probs_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

        rejection_rate = float(1.0 - np.mean(gate_arr))
        if np.sum(gate_arr) > 0:
            acc_with_gate = float(accuracy_score(y_true_arr[gate_arr], preds_arr[gate_arr]))
        else:
            acc_with_gate = np.nan

        results.append(
            {
                "snr_db": snr,
                "acc_without_gate": round(acc_no_gate, 4),
                "auc_without_gate": round(auc_no_gate, 4),
                "acc_with_gate": round(acc_with_gate, 4) if not np.isnan(acc_with_gate) else None,
                "gate_rejection_rate_pct": round(rejection_rate * 100.0, 1),
            }
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    (BENCHMARKS_DIR / "stress_test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Plot robustness curve
    snrs = [r["snr_db"] for r in results]
    acc_no = [r["acc_without_gate"] * 100 for r in results]
    acc_with = [r["acc_with_gate"] * 100 if r["acc_with_gate"] is not None else None for r in results]
    rej = [r["gate_rejection_rate_pct"] for r in results]

    _fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(snrs, acc_no, marker="o", color="#ef4444", linewidth=2, label="Accuracy Without Quality Gate (%)")
    valid_pts = [(s, a) for s, a in zip(snrs, acc_with) if a is not None]
    if valid_pts:
        ax1.plot(
            [p[0] for p in valid_pts],
            [p[1] for p in valid_pts],
            marker="s",
            color="#22c55e",
            linewidth=2,
            label="Accuracy With Quality Gate (%)",
        )
    ax1.set_xlabel("Additive Noise SNR (dB) + 300–3400 Hz Mic Bandpass")
    ax1.set_ylabel("Screening Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.invert_xaxis()

    ax2 = ax1.twinx()
    ax2.bar(snrs, rej, width=1.5, alpha=0.25, color="#38bdf8", label="Quality Gate Rejection Rate (%)")
    ax2.set_ylabel("Quality Gate Rejection Rate (%)")
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")
    plt.title("VoxPulse AI — Domain-Shift & Noise Robustness Stress-Test")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "robustness_curve.png", dpi=150)
    plt.close()

    print(f"[Stress-Test] Saved robustness curve to {REPORTS_DIR / 'robustness_curve.png'}")
    return {"results": results}


if __name__ == "__main__":
    run_stress_test()
