"""VoxPulse AI — Interactive Clinical Dashboard with Quality Gate, Abstention & Radar XAI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import spectrogram

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    PROJECT_NAME,
    RAW_DATA_DIR,
)
from src.predict import predict_audio

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Clinical Voice Biomarker Screening",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _plot_waveform(y: np.ndarray, sr: int) -> go.Figure:
    time_axis = np.linspace(0, len(y) / sr, num=len(y))
    step = max(1, len(y) // 2500)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=time_axis[::step],
            y=y[::step],
            mode="lines",
            line={"color": "#38bdf8", "width": 1.4},
            name="Amplitude",
        )
    )
    fig.update_layout(
        title="Normalized Audio Waveform",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        height=280,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        template="plotly_dark",
    )
    return fig


def _plot_spectrogram(y: np.ndarray, sr: int) -> go.Figure:
    freqs, times, Sxx = spectrogram(y, fs=sr, nperseg=512, noverlap=384)
    freq_mask = freqs <= 6000
    Sxx_db = 10.0 * np.log10(Sxx[freq_mask, :] + 1e-10)
    fig = go.Figure(
        data=go.Heatmap(
            x=times,
            y=freqs[freq_mask],
            z=Sxx_db,
            colorscale="Viridis",
            colorbar={"title": "dB"},
        )
    )
    fig.update_layout(
        title="Acoustic Spectrogram (0–6 kHz Harmonic Profile)",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=280,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        template="plotly_dark",
    )
    return fig


def _plot_radar_xai(radar_profile: list[dict]) -> go.Figure:
    categories = [r["biomarker"] for r in radar_profile]
    patient_vals = [r["patient_deviation_sigma"] for r in radar_profile]
    healthy_vals = [r["healthy_baseline"] for r in radar_profile]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=healthy_vals + [healthy_vals[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Healthy Reference Band (1σ)",
            line={"color": "#22c55e", "dash": "dash"},
            fillcolor="rgba(34, 197, 94, 0.15)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=patient_vals + [patient_vals[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="Patient Voice Deviation (|Z| σ)",
            line={"color": "#f43f5e", "width": 2},
            fillcolor="rgba(244, 63, 94, 0.25)",
        )
    )
    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 4]}},
        title="Clinical Biomarker Radar (Deviation vs. Healthy Baseline)",
        height=380,
        margin={"l": 40, "r": 40, "t": 50, "b": 30},
        template="plotly_dark",
    )
    return fig


def _load_metrics() -> dict | None:
    if not METRICS_ARTIFACT_PATH.exists():
        return None
    return json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))


def main() -> None:
    st.title(f"🎙️ {PROJECT_NAME} — Clinical Voice Biomarker Screening")
    st.caption(
        "Signal Processing + Calibrated Machine Learning + Uncertainty-Aware Abstention + Biomarker XAI"
    )

    metrics_data = _load_metrics()

    with st.sidebar:
        st.header("System Status")
        if MODEL_ARTIFACT_PATH.exists() and metrics_data:
            st.success(f"Model Ready: **{metrics_data['best_model']} (Calibrated)**")
            c1, c2 = st.columns(2)
            c1.metric("Samples", metrics_data["n_samples_total"])
            c2.metric("Features", metrics_data["n_features"])
            st.metric("Calibrated Brier Score", metrics_data.get("calibrated_brier_score", "N/A"))
        else:
            st.error("Model not trained yet.")
            st.code("python -m src.train --demo-data", language="bash")
            st.stop()

        st.divider()
        st.subheader("Demo Audio Samples")
        sample_files = sorted(list((RAW_DATA_DIR / "healthy").glob("*.wav"))[:3]) + sorted(
            list((RAW_DATA_DIR / "pathology").glob("*.wav"))[:3]
        )
        selected_sample = None
        if sample_files:
            options = ["None"] + [f"{p.parent.name}/{p.name}" for p in sample_files]
            choice = st.selectbox("Quick-load a .wav sample:", options)
            if choice != "None":
                selected_sample = RAW_DATA_DIR / choice

        enforce_gate = st.toggle("Enforce Audio Quality Gate (SNR)", value=True)

        st.divider()
        st.warning(
            "**Clinical Disclaimer:** Academic ML prototype for educational/research use only. "
            "Not a certified medical diagnostic device."
        )

    tab_screen, tab_bench, tab_lifecycle = st.tabs(
        ["🔬 Live Voice Screening", "📊 Model Benchmarking", "🧭 2027 Architecture & CRISP-DM"]
    )

    with tab_screen:
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            uploaded_file = st.file_uploader("Upload a sustained-vowel `.wav` recording", type=["wav"])
        with col_in2:
            recorded_audio = st.audio_input("Or record your voice directly (sustained /a/ for 3s)")

        audio_source = None
        source_label = ""
        if recorded_audio is not None:
            audio_source = recorded_audio.getvalue()
            source_label = "Microphone Recording"
        elif uploaded_file is not None:
            audio_source = uploaded_file.getvalue()
            source_label = uploaded_file.name
        elif selected_sample is not None:
            audio_source = selected_sample
            source_label = f"{selected_sample.parent.name}/{selected_sample.name}"

        if audio_source is None:
            st.info("Upload a `.wav` file, record with your microphone, or pick a demo sample from the sidebar.")
        else:
            st.markdown(f"**Analyzing:** `{source_label}`")
            st.audio(audio_source)

            with st.spinner("Running Quality Gate, Signal Processing & Calibrated Inference..."):
                result = predict_audio(audio_source, enforce_quality_gate=enforce_gate)

            qg = result["quality_gate"]
            if qg["passed"]:
                st.success(
                    f"✅ **Audio Quality Gate Passed** — SNR: `{qg['snr_db']} dB` | "
                    f"Active Voice: `{qg['active_ratio']}%` | Clipping: `{qg['clipping_pct']}%`"
                )
            else:
                st.error(
                    f"🚫 **Audio Quality Gate Failed:** {' '.join(qg['reasons'])} "
                    f"(SNR: `{qg['snr_db']} dB`, Active: `{qg['active_ratio']}%`)"
                )

            # Clinical Decision Banner
            decision = result["clinical_decision"]
            if "Uncertain" in decision:
                st.warning(f"⚠️ **Clinical Decision:** {decision} (Human-in-the-Loop recommended)")
            elif "Abstained" in decision:
                st.error(f"🛑 **Clinical Decision:** {decision}")
            elif result["predicted_class"] == 1:
                st.error(f"🔴 **Clinical Decision:** {decision}")
            else:
                st.success(f"🟢 **Clinical Decision:** {decision}")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Screening Label", result["predicted_label"])
            k2.metric("Calibrated Probability", f"{result['pathology_probability'] * 100:.1f}%")
            k3.metric("Risk Tier", result["risk_tier"])
            k4.metric("Active Model", result["model_name"])

            feats = result["features"]
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Pitch F0 Mean", f"{feats['f0_mean']:.1f} Hz")
            b2.metric("Jitter (Relative)", f"{feats['jitter_rel']:.4f}")
            b3.metric("Shimmer (Relative)", f"{feats['shimmer_rel']:.4f}")
            b4.metric("HNR (dB)", f"{feats['hnr_db']:.2f} dB")

            v1, v2 = st.columns(2)
            with v1:
                st.plotly_chart(_plot_waveform(result["waveform"], result["sample_rate"]), use_container_width=True)
            with v2:
                st.plotly_chart(_plot_spectrogram(result["waveform"], result["sample_rate"]), use_container_width=True)

            # Innovation 3: Radar XAI + Top Biomarker Impact
            x1, x2 = st.columns(2)
            with x1:
                st.plotly_chart(_plot_radar_xai(result["radar_profile"]), use_container_width=True)
            with x2:
                exp_df = pd.DataFrame(result["top_biomarkers"])
                fig_exp = px.bar(
                    exp_df.sort_values("impact_score", ascending=True),
                    x="impact_score",
                    y="feature",
                    orientation="h",
                    color="z_score_vs_healthy",
                    color_continuous_scale="RdBu_r",
                    hover_data=["value", "z_score_vs_healthy"],
                    title="Top Acoustic Biomarkers Driving Prediction",
                    template="plotly_dark",
                )
                fig_exp.update_layout(height=380, margin={"l": 20, "r": 20, "t": 50, "b": 30})
                st.plotly_chart(fig_exp, use_container_width=True)

    with tab_bench:
        st.subheader("Cross-Validation & Held-Out Test Performance")
        rows = []
        for model_name, m in metrics_data["models"].items():
            rows.append(
                {
                    "Model": model_name,
                    "CV ROC-AUC": f"{m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}",
                    "Test ROC-AUC": m["test_roc_auc"],
                    "Recall (Sensitivity)": m["test_recall_sensitivity"],
                    "Specificity": m["test_specificity"],
                    "F1-Score": m["test_f1"],
                    "Brier Score": m.get("brier_score", "N/A"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            for model_name, m in metrics_data["models"].items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=m["roc_curve"]["fpr"],
                        y=m["roc_curve"]["tpr"],
                        mode="lines",
                        name=f"{model_name} (AUC={m['test_roc_auc']:.3f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line={"dash": "dash", "color": "gray"},
                    name="Random Baseline",
                )
            )
            fig_roc.update_layout(
                title="ROC Curves Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Sensitivity)",
                template="plotly_dark",
                height=380,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with c2:
            best_m = metrics_data["models"][metrics_data["best_model"]]
            cm = np.array(best_m["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted Healthy", "Predicted Pathology"],
                y=["Actual Healthy", "Actual Pathology"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {metrics_data['best_model']}",
                template="plotly_dark",
            )
            fig_cm.update_layout(height=380)
            st.plotly_chart(fig_cm, use_container_width=True)

    with tab_lifecycle:
        st.subheader(f"{PROJECT_NAME} — 2027 Innovations & CRISP-DM Lifecycle")
        st.markdown(
            """
### 4 Key Healthcare AI Innovations
1. **Audio Quality Gate (`src/quality_gate.py`):** Automatically checks Signal-to-Noise Ratio (SNR), clipping, and vocal activity before inference (*Garbage In, Garbage Out* prevention).
2. **Uncertainty-Aware Abstention (`src/predict.py`):** Probabilities inside the clinical gray zone (`40%–65%`) trigger an **Uncertain — Refer to Specialist** flag (*Human-in-the-Loop* safety).
3. **Clinical Biomarker Radar XAI:** Visualizes patient voice deviation (`|Z| σ`) across Jitter, Shimmer, HNR, F0 variability, Spectral Centroid, and Energy Dynamics against the healthy baseline.
4. **Probability Calibration & Sensitivity-First Threshold (`src/train.py`):** Uses `CalibratedClassifierCV` (Platt Scaling) + a sensitivity-prioritized decision threshold (`0.45`) to minimize False Negatives.
"""
        )


if __name__ == "__main__":
    main()
