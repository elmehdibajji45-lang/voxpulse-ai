"""Inference, Quality Gate, Uncertainty-Aware Abstention, and Radar XAI for VoxPulse AI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.audio_features import extract_features_from_file
from src.config import (
    CLASS_LABELS,
    CLINICAL_THRESHOLD,
    MODEL_ARTIFACT_PATH,
    UNCERTAINTY_HIGH,
    UNCERTAINTY_LOW,
)
from src.quality_gate import evaluate_audio_quality

RADAR_BIOMARKERS = [
    ("jitter_rel", "Jitter (Pitch Instability)"),
    ("shimmer_rel", "Shimmer (Amp Instability)"),
    ("hnr_db", "HNR (Harmonic Clarity)"),
    ("f0_std", "F0 Variability"),
    ("spectral_centroid_mean", "Spectral Centroid"),
    ("rms_energy_std", "Energy Dynamics"),
]


def load_model_bundle(model_path: Path = MODEL_ARTIFACT_PATH) -> dict[str, Any]:
    """Load the serialized joblib model bundle."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{model_path}'. Run 'python -m src.train --demo-data' first."
        )
    return joblib.load(model_path)


def _uncertainty_decision(pathology_prob: float) -> tuple[str, str]:
    """Return (clinical_decision, risk_tier) with Uncertainty-Aware Abstention."""
    if UNCERTAINTY_LOW <= pathology_prob < UNCERTAINTY_HIGH:
        return "Uncertain — Refer to Specialist", "Uncertain (Gray Zone)"
    if pathology_prob >= UNCERTAINTY_HIGH:
        return "Pathology Screening Positive", "High Risk"
    return "Healthy / Low Risk", "Low Risk"


def predict_audio(
    source: str | Path | bytes | io.BytesIO,
    model_path: Path = MODEL_ARTIFACT_PATH,
    enforce_quality_gate: bool = True,
) -> dict[str, Any]:
    """Run Quality Gate, acoustic feature extraction, calibrated ML inference, and XAI."""
    bundle = load_model_bundle(model_path)
    pipeline = bundle["pipeline"]
    feature_names: list[str] = bundle["feature_names"]
    healthy_ref = bundle.get("healthy_reference", {})
    feat_imp = bundle.get("feature_importance", {})
    threshold = float(bundle.get("clinical_threshold", CLINICAL_THRESHOLD))

    features, waveform, sr = extract_features_from_file(source)
    quality = evaluate_audio_quality(waveform, sr)

    X_input = pd.DataFrame([[features[name] for name in feature_names]], columns=feature_names)
    probs = pipeline.predict_proba(X_input)[0]
    pathology_prob = float(probs[1])
    pred_class = int(pathology_prob >= threshold)

    clinical_decision, risk_tier = _uncertainty_decision(pathology_prob)
    if enforce_quality_gate and not quality["passed"]:
        clinical_decision = "Abstained — Audio Quality Gate Failed"
        risk_tier = "Invalid Signal"

    ref_means = healthy_ref.get("mean", {})
    ref_stds = healthy_ref.get("std", {})

    # Top biomarker deviations weighted by model importance
    explanations: list[tuple[str, float, float, float]] = []
    for name in feature_names:
        val = features[name]
        mean_h = ref_means.get(name, val)
        std_h = ref_stds.get(name, 1.0) or 1.0
        z_score = (val - mean_h) / std_h
        imp = feat_imp.get(name, 0.01)
        explanations.append((name, val, z_score, abs(z_score) * imp))

    explanations.sort(key=lambda item: item[3], reverse=True)
    top_biomarkers = [
        {
            "feature": name,
            "value": round(val, 4),
            "z_score_vs_healthy": round(z, 2),
            "impact_score": round(score, 4),
        }
        for name, val, z, score in explanations[:8]
    ]

    # Structured 6-axis Radar XAI profile vs Healthy baseline
    radar_profile = []
    for feat_key, label in RADAR_BIOMARKERS:
        val = features.get(feat_key, 0.0)
        mean_h = ref_means.get(feat_key, val)
        std_h = ref_stds.get(feat_key, 1.0) or 1.0
        z_abs = min(4.0, abs((val - mean_h) / std_h))
        radar_profile.append(
            {
                "biomarker": label,
                "patient_deviation_sigma": round(z_abs, 2),
                "healthy_baseline": 1.0,
            }
        )

    return {
        "predicted_class": pred_class,
        "predicted_label": CLASS_LABELS[pred_class],
        "clinical_decision": clinical_decision,
        "pathology_probability": round(pathology_prob, 4),
        "healthy_probability": round(float(probs[0]), 4),
        "risk_tier": risk_tier,
        "model_name": bundle["model_name"],
        "quality_gate": quality,
        "features": features,
        "top_biomarkers": top_biomarkers,
        "radar_profile": radar_profile,
        "waveform": waveform,
        "sample_rate": sr,
    }
