# LinkedIn Post — VoxPulse AI

## Main Post (Copy & Paste — No external link in body)

I just built **v1** of a 100% local **Neuro-Symbolic Healthcare AI** platform that screens for vocal pathologies offline on consumer hardware (32GB RAM / GTX 1650).

Most ML voice projects stop at a Jupyter notebook and an accuracy number. With **VoxPulse AI**, I wanted to see what happens when you combine Signal Processing, Formal Logic, and Local RAG into one auditable clinical triage workflow:

• **Real Clinical Data & Zero-Leakage ML:** Trained on 208 real sustained `/a/` recordings from the PhysioNet VOICED database using `StratifiedGroupKFold` (0 patient overlap), Platt calibration (`CalibratedClassifierCV`), and sensitivity-first thresholding (`Recall = 1.000`, `Test ROC-AUC = 0.625`, `Brier = 0.1946`).
• **Noise Stress-Test & Audio Quality Gate:** Built a pre-inference SNR/clipping gate that rejects 100% of severely degraded recordings (`5 dB` SNR + 300–3400 Hz mic bandpass) instead of returning overconfident garbage.
• **Symbolic Expert System (SWI-Prolog):** Asserts patient acoustic biomarkers (`Jitter`, `Shimmer`, `HNR`, `F0`) + clinical symptoms into 8 formal First-Order Logic rules for an auditable triage trace and gray-zone abstention (`40%–65%`).
• **100% Local Clinical RAG:** `all-MiniLM-L6-v2` + `FAISS` + local `Ollama` grounded in ENT referral SOPs with exact source citations and zero cloud data leakage.

This is still **v1**—an early open-source foundation—and I'll keep iterating on it (expanding clinical datasets, multi-class pathology differentiation, and deeper acoustic modeling).

GitHub repo link in the first comment 👇

#HealthcareAI #MachineLearning #NeuroSymbolicAI #LocalAI #OpenSource

---

## First Comment (Post immediately after publishing)

Here is the full open-source repository (CRISP-DM pipeline, SWI-Prolog rules, local RAG, and Streamlit dashboard):
👉 https://github.com/elmehdibajji45-lang/voxpulse-ai

Would love feedback from anyone working on vocal biomarkers, clinical XAI, or neuro-symbolic AI — feel free to clone, run `pytest`, or drop a star! ⭐
