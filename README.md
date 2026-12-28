# VoxPulse AI — Hybrid Clinical Voice Biomarker Platform

[![CI](https://github.com/elmehdibajji45-lang/voxpulse-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/elmehdibajji45-lang/voxpulse-ai/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B.svg)](https://streamlit.io/)

![VoxPulse AI Walkthrough](assets/demo_voxpulse.gif)

**VoxPulse AI** is a 100% local, production-grade **Hybrid Clinical AI Platform** unifying three complementary AI paradigms:
1. **Pillar 1 — Machine Learning & Signal Processing (`CRISP-DM`, `joblib`):** Extracts 43 vocal biomarkers, enforces an **Audio Quality Gate**, trains with zero-leakage **`StratifiedGroupKFold`**, calibrates probabilities (`CalibratedClassifierCV`), and runs noise/bandpass stress-tests.
2. **Pillar 2 — Système Expert en Santé (`SWI-Prolog`):** Formal First-Order Predicate Logic rules (`expert_system/clinical_rules.pl`) providing auditable symbolic triage verdicts and reasoning traces.
3. **Pillar 3 — Assistant IA Clinique (`Local RAG`):** `SentenceTransformers` (`all-MiniLM-L6-v2`) + `FAISS` + local `Ollama`, grounded in ENT clinical SOPs with strict source citations and patient-context injection.

---

## Screenshots Gallery

<details open>
<summary>Click to expand / collapse platform screenshots</summary>

| Voice Screening & 6-Axis Radar XAI | SWI-Prolog Symbolic Triage Trace |
| :---: | :---: |
| ![Voice Screening XAI](assets/screenshots/01_voice_screening_xai.png) | ![Prolog Expert Trace](assets/screenshots/02_prolog_expert_trace.png) |

| Local Clinical RAG + Citations | Noise & Bandpass Robustness Stress-Test |
| :---: | :---: |
| ![Clinical RAG](assets/screenshots/03_clinical_rag_citations.png) | ![Robustness Curve](assets/screenshots/04_robustness_benchmark.png) |

</details>

---

## Architecture

```mermaid
flowchart LR
    A["Raw Voice (.wav / Mic)"] --> B["Audio Quality Gate (SNR, Clipping, VAD)"]
    B -->|Pass| C["43 Acoustic Biomarkers (MFCC, F0, Jitter, Shimmer, HNR)"]
    B -->|Reject| R["Re-enregistrement requis"]
    C --> D["Calibrated ML Pipeline (joblib)"]
    D --> E["SWI-Prolog Expert System (clinical_rules.pl)"]
    E --> F["Local Clinical RAG (FAISS + Ollama)"]
    D --> G["Unified Streamlit Clinical UI + PDF Export"]
    E --> G
    F --> G
```

---

## PhysioNet VOICED Benchmark (208 Real Patients, Zero Patient Leakage)

| Model | CV ROC-AUC (5-Fold Group) | Test ROC-AUC | Recall (Sensitivity) | Specificity | F1-Score | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF) — Calibrated** ⭐ | `0.575` | **`0.625`** | **`1.000`** | `0.000` | `0.849` | `0.188` |
| **Random Forest** | `0.532` | `0.613` | `0.968` | `0.091` | `0.845` | `0.187` |
| **Logistic Regression** | `0.512` | `0.610` | `0.516` | `0.636` | `0.628` | `0.254` |
| **XGBoost** | `0.508` | `0.572` | `0.935` | `0.091` | `0.817` | `0.222` |

---

## 2-Command Quickstart

```bash
# 1. Install dependencies & train ('--dataset voiced' for real PhysioNet VOICED, or '--dataset demo' for synthetic)
pip install -r requirements.txt && python -m src.train --dataset voiced

# 2. Launch the 3-Tab Unified Clinical Platform
streamlit run app.py
```

---

## Stress-Test & Testing
```bash
python -m src.stress_test   # Generates reports/robustness_curve.png (SNR 20 -> 5 dB)
ruff check .                # Zero-error lint check
pytest -v                   # Runs Quality Gate, 43-feature, Zero-Leakage, Prolog & RAG tests
```

## Clinical & Ethical Disclaimer
> **Clinical Decision Support — Not a Medical Diagnosis.** Academic prototype for research and educational use only.
