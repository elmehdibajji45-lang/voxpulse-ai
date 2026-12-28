"""VoxPulse AI — Unified Hybrid Clinical AI Platform (ML/DM + SWI-Prolog + Local Clinical RAG)."""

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

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    PROJECT_NAME,
    RAW_DATA_DIR,
)
from src.pdf_report import generate_clinical_pdf_bytes
from src.predict import predict_audio
from src.prolog_engine import build_patient_facts, run_prolog_triage
from src.rag_assistant import LocalClinicalRAG

st.set_page_config(
    page_title=f"{PROJECT_NAME} | Hybrid Clinical AI Platform",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_rag_engine() -> LocalClinicalRAG:
    rag = LocalClinicalRAG()
    rag.build_index()
    return rag


def _plot_waveform(y: np.ndarray, sr: int) -> go.Figure:
    time_axis = np.linspace(0, len(y) / sr, num=len(y))
    step = max(1, len(y) // 2500)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_axis[::step], y=y[::step], mode="lines", line={"color": "#38bdf8", "width": 1.4}))
    fig.update_layout(title="Normalized Audio Waveform", xaxis_title="Time (s)", yaxis_title="Amplitude", height=260, margin={"l": 20, "r": 20, "t": 40, "b": 20}, template="plotly_dark")
    return fig


def _plot_spectrogram(y: np.ndarray, sr: int) -> go.Figure:
    freqs, times, Sxx = spectrogram(y, fs=sr, nperseg=512, noverlap=384)
    mask = freqs <= 6000
    Sxx_db = 10.0 * np.log10(Sxx[mask, :] + 1e-10)
    fig = go.Figure(data=go.Heatmap(x=times, y=freqs[mask], z=Sxx_db, colorscale="Viridis", colorbar={"title": "dB"}))
    fig.update_layout(title="Acoustic Spectrogram (0–6 kHz)", xaxis_title="Time (s)", yaxis_title="Frequency (Hz)", height=260, margin={"l": 20, "r": 20, "t": 40, "b": 20}, template="plotly_dark")
    return fig


def _plot_radar_xai(radar_profile: list[dict]) -> go.Figure:
    cats = [r["biomarker"] for r in radar_profile]
    p_vals = [r["patient_deviation_sigma"] for r in radar_profile]
    h_vals = [r["healthy_baseline"] for r in radar_profile]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=h_vals + [h_vals[0]], theta=cats + [cats[0]], fill="toself", name="Healthy Baseline (1σ)", line={"color": "#22c55e", "dash": "dash"}, fillcolor="rgba(34, 197, 94, 0.15)"))
    fig.add_trace(go.Scatterpolar(r=p_vals + [p_vals[0]], theta=cats + [cats[0]], fill="toself", name="Patient Deviation (|Z| σ)", line={"color": "#f43f5e", "width": 2}, fillcolor="rgba(244, 63, 94, 0.25)"))
    fig.update_layout(polar={"radialaxis": {"visible": True, "range": [0, 4]}}, title="6-Axis Biomarker Radar XAI", height=360, margin={"l": 40, "r": 40, "t": 50, "b": 30}, template="plotly_dark")
    return fig


def _load_metrics() -> dict | None:
    if not METRICS_ARTIFACT_PATH.exists():
        return None
    return json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))


def main() -> None:
    st.title(f"🎙️ {PROJECT_NAME} — Hybrid Clinical AI Platform")
    st.caption("Pillar 1: Calibrated ML/DM + XAI  |  Pillar 2: SWI-Prolog Expert System  |  Pillar 3: Local Clinical RAG")

    metrics_data = _load_metrics()
    with st.sidebar:
        st.header("System Status")
        if MODEL_ARTIFACT_PATH.exists() and metrics_data:
            st.success(f"Model: **{metrics_data['best_model']} (Calibrated)**")
            c1, c2 = st.columns(2)
            c1.metric("Samples", metrics_data["n_samples_total"])
            c2.metric("Features", metrics_data["n_features"])
            st.caption(f"Dataset: `{metrics_data.get('dataset', 'demo')}` | Brier: `{metrics_data.get('calibrated_brier_score', 'N/A')}`")
        else:
            st.error("Model not trained yet.")
            st.code("python -m src.train --dataset demo", language="bash")
            st.stop()

        st.divider()
        st.subheader("One-Click Sample Audios")
        sample_choice = None
        h_samples = sorted((RAW_DATA_DIR / "healthy").glob("*.wav"))[:1]
        p_samples = sorted((RAW_DATA_DIR / "pathology").glob("*.wav"))[:1]
        b_col1, b_col2 = st.columns(2)
        if h_samples and b_col1.button("Load Healthy"):
            st.session_state["sample_path"] = str(h_samples[0])
        if p_samples and b_col2.button("Load Pathology"):
            st.session_state["sample_path"] = str(p_samples[0])
        if "sample_path" in st.session_state:
            sample_choice = Path(st.session_state["sample_path"])

        enforce_gate = st.toggle("Enforce Audio Quality Gate (SNR)", value=True)
        st.divider()
        st.warning("Clinical Decision Support — Not a Medical Diagnosis.")

    tab1, tab2, tab3 = st.tabs(
        [
            "🔬 1. Voice Screening & ML/XAI",
            "🧠 2. Système Expert (SWI-Prolog)",
            "💬 3. Assistant IA Clinique (Local RAG)",
        ]
    )

    with tab1:
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            uploaded = st.file_uploader("Upload sustained-vowel `.wav`", type=["wav"])
        with col_in2:
            recorded = st.audio_input("Or record live (3s sustained /a/)")

        audio_source = None
        source_label = ""
        if recorded is not None:
            audio_source = recorded.getvalue()
            source_label = "Microphone Recording"
        elif uploaded is not None:
            audio_source = uploaded.getvalue()
            source_label = uploaded.name
        elif sample_choice is not None and sample_choice.exists():
            audio_source = sample_choice
            source_label = f"{sample_choice.parent.name}/{sample_choice.name}"

        if audio_source is None:
            st.info("Upload a `.wav`, record with your microphone, or click **Load Healthy / Load Pathology** in the sidebar.")
        else:
            st.markdown(f"**Active Recording:** `{source_label}`")
            st.audio(audio_source)
            with st.spinner("Running Quality Gate, 43-Biomarker Extraction & Calibrated Inference..."):
                result = predict_audio(audio_source, enforce_quality_gate=enforce_gate)
                st.session_state["latest_screening"] = result

            qg = result["quality_gate"]
            if qg["passed"]:
                st.success(f"✅ **Quality Gate Passed** — SNR: `{qg['snr_db']} dB` | Active: `{qg['active_ratio']}%` | Clipping: `{qg['clipping_pct']}%`")
            else:
                st.error(f"🚫 **Quality Gate Rejected:** {' '.join(qg['reasons'])}")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("ML Screening", result["predicted_label"])
            k2.metric("Calibrated Probability", f"{result['pathology_probability'] * 100:.1f}%")
            k3.metric("Risk Tier", result["risk_tier"])
            k4.metric("F0 Mean / HNR", f"{result['features']['f0_mean']:.0f} Hz / {result['features']['hnr_db']:.1f} dB")

            v1, v2 = st.columns(2)
            with v1:
                st.plotly_chart(_plot_waveform(result["waveform"], result["sample_rate"]), use_container_width=True)
            with v2:
                st.plotly_chart(_plot_spectrogram(result["waveform"], result["sample_rate"]), use_container_width=True)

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
                    title="Top 8 Biomarkers Driving Prediction",
                    template="plotly_dark",
                )
                fig_exp.update_layout(height=360, margin={"l": 20, "r": 20, "t": 50, "b": 30})
                st.plotly_chart(fig_exp, use_container_width=True)

            pdf_bytes = generate_clinical_pdf_bytes(
                result,
                prolog_result=st.session_state.get("latest_prolog"),
            )
            st.download_button(
                label="📄 Export Clinical Triage PDF",
                data=pdf_bytes,
                file_name="voxpulse_clinical_triage_report.pdf",
                mime="application/pdf",
            )

    with tab2:
        st.subheader("Neuro-Symbolic Clinical Triage (Logique des Prédicats / SWI-Prolog)")
        screening = st.session_state.get("latest_screening")
        if not screening:
            st.info("Run a voice screening in **Tab 1** first to assert patient acoustic facts.")
        else:
            st.markdown("**Select Observed Clinical Symptoms:**")
            sc1, sc2, sc3, sc4 = st.columns(4)
            s_hoarse = sc1.checkbox("Enrouement (hoarseness)")
            s_fatigue = sc2.checkbox("Fatigue vocale (vocal_fatigue)")
            s_tremor = sc3.checkbox("Tremblement (tremor)")
            s_dur = sc4.checkbox("Durée > 2 semaines (duration_over_2w)")

            symptoms = []
            if s_hoarse:
                symptoms.append("hoarseness")
            if s_fatigue:
                symptoms.append("vocal_fatigue")
            if s_tremor:
                symptoms.append("tremor")
            if s_dur:
                symptoms.append("duration_over_2w")

            facts = build_patient_facts(
                patient_id="patient_active",
                quality_passed=screening["quality_gate"]["passed"],
                ml_prob=screening["pathology_probability"],
                features=screening["features"],
                symptoms=symptoms,
            )
            prolog_res = run_prolog_triage(facts)
            st.session_state["latest_prolog"] = prolog_res

            st.info(f"**Engine Backend:** `{prolog_res['engine_backend']}`")
            st.success(f"⚖️ **Symbolic Triage Verdict:** `{prolog_res['verdict']}`")

            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**Asserted Prolog Facts:**")
                st.code("\n".join(facts["prolog_facts"]), language="prolog")
            with p2:
                st.markdown("**Fired Rules & Auditable Reasoning Trace:**")
                if prolog_res["explanations"]:
                    for ex in prolog_res["explanations"]:
                        st.markdown(f"- **`{ex['rule_id']}`**: {ex['justification']}")
                else:
                    st.write("Default standard evaluation rule applied.")

    with tab3:
        st.subheader("Assistant IA Clinique (100% Local RAG: SentenceTransformers + FAISS + Ollama)")
        rag = get_rag_engine()
        ollama_model = rag.detect_ollama_model()
        st.caption(f"Vector Index: `{len(rag.chunks)} chunks` | LLM Backend: `{ollama_model or 'Extractive Fallback (start Ollama for full LLM)'}`")

        user_q = st.text_input(
            "Ask a clinical question about this patient or ENT protocols:",
            placeholder="Explain this patient's Jitter/HNR profile and recommended next steps according to clinic protocol.",
        )
        if st.button("Ask Clinical Assistant") and user_q.strip():
            screening = st.session_state.get("latest_screening")
            prolog_res = st.session_state.get("latest_prolog")
            ctx = None
            if screening:
                ctx = dict(screening)
                ctx["prolog_verdict"] = (prolog_res or {}).get("verdict", "Not evaluated yet")

            with st.spinner("Retrieving clinical protocols & generating grounded response..."):
                rag_out = rag.answer_question(user_q, patient_context=ctx)

            st.caption(f"Backend used: `{rag_out['backend']}`")
            st.markdown(rag_out["answer"])
            with st.expander("📚 Retrieved Source Citations (knowledge_base/)"):
                for src in rag_out["sources"]:
                    st.markdown(f"**{src['doc_name']}** (chunk `{src['chunk_id']}`, score `{src['score']}`)")
                    st.write(src["text"])
                    st.divider()


if __name__ == "__main__":
    main()
