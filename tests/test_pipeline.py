"""Automated test suite for VoxPulse AI: Quality Gate, ML/GroupKFold, Prolog, and RAG."""

from pathlib import Path

import numpy as np

from src.audio_features import extract_features_from_file
from src.data_loader import generate_demo_dataset
from src.predict import predict_audio
from src.prolog_engine import build_patient_facts, run_prolog_triage
from src.quality_gate import evaluate_audio_quality
from src.rag_assistant import LocalClinicalRAG
from src.train import run_training


def test_quality_gate_rejects_silence() -> None:
    """Verify Audio Quality Gate rejects empty/silent audio."""
    silent = np.zeros(22050 * 2, dtype=np.float32)
    res = evaluate_audio_quality(silent, sr=22050)
    assert res["passed"] is False
    assert len(res["reasons"]) >= 1


def test_43_feature_extraction(tmp_path: Path) -> None:
    """Verify demo audio generation and 43 acoustic biomarker extraction."""
    raw_dir = tmp_path / "raw"
    healthy_dir, _ = generate_demo_dataset(raw_dir=raw_dir, n_per_class=4)
    wav_file = next(healthy_dir.glob("*.wav"))
    feats, y, sr = extract_features_from_file(wav_file)
    assert sr == 22050
    assert len(y) == 22050 * 3
    assert len(feats) == 43
    assert {"jitter_rel", "shimmer_rel", "hnr_db", "mfcc_1_mean"}.issubset(feats.keys())


def test_zero_patient_leakage_training_and_inference(tmp_path: Path, monkeypatch) -> None:
    """Verify StratifiedGroupKFold zero-leakage training, joblib export, and inference."""
    import src.config as cfg
    import src.data_loader as dl
    import src.predict as pr
    import src.train as tr

    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    bench_dir = tmp_path / "reports" / "benchmarks"
    model_path = models_dir / "voxpulse_calibrated.joblib"
    metrics_path = bench_dir / "metrics.json"
    features_csv = proc_dir / "vocal_biomarkers_features.csv"

    for mod in (cfg, dl, tr, pr):
        for attr, val in [
            ("RAW_DATA_DIR", raw_dir),
            ("PROCESSED_DATA_DIR", proc_dir),
            ("MODELS_DIR", models_dir),
            ("BENCHMARKS_DIR", bench_dir),
            ("MODEL_ARTIFACT_PATH", model_path),
            ("METRICS_ARTIFACT_PATH", metrics_path),
            ("FEATURES_CSV_PATH", features_csv),
        ]:
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, val)

    summary = run_training(dataset="demo", n_demo_per_class=15)
    assert summary["zero_patient_leakage_verified"] is True
    assert model_path.exists()
    assert metrics_path.exists()

    sample_wav = next((raw_dir / "pathology").glob("*.wav"))
    pred = predict_audio(sample_wav, model_path=model_path)
    assert pred["quality_gate"]["passed"] is True
    assert len(pred["radar_profile"]) == 6


def test_prolog_expert_system_rules() -> None:
    """Verify symbolic clinical triage rules fire accurately."""
    facts_reject = build_patient_facts("p1", False, 0.90, {}, [])
    res_reject = run_prolog_triage(facts_reject)
    assert res_reject["verdict"] == "Re-enregistrement requis"

    facts_uncertain = build_patient_facts("p2", True, 0.52, {}, [])
    res_uncertain = run_prolog_triage(facts_uncertain)
    assert res_uncertain["verdict"] == "Refer_Specialist_Uncertain"

    facts_organic = build_patient_facts(
        "p3",
        True,
        0.88,
        {"jitter_rel": 0.05, "shimmer_rel": 0.20, "hnr_db": 4.0},
        ["duration_over_2w"],
    )
    res_organic = run_prolog_triage(facts_organic)
    assert res_organic["verdict"] == "Suspicion_Dysphonie_Organique_ORL_Urgent"
    assert any(e["rule_id"] == "R3_ORGANIC_DYSPHONIA" for e in res_organic["explanations"])


def test_rag_retrieval_citations() -> None:
    """Verify FAISS indexing and source-grounded retrieval from knowledge_base/."""
    rag = LocalClinicalRAG()
    n_chunks = rag.build_index()
    assert n_chunks >= 3
    hits = rag.retrieve("ENT referral criteria for hoarseness over 2 weeks", top_k=2)
    assert len(hits) == 2
    assert any("02_ent_dysphonia_referral_sop.md" in h["doc_name"] for h in hits)
