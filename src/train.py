"""End-to-end CRISP-DM ML training pipeline for VoxPulse AI (StratifiedGroupKFold + Calibration)."""

from __future__ import annotations

import argparse
import json
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import (
    BENCHMARKS_DIR,
    CLINICAL_THRESHOLD,
    CV_FOLDS,
    FEATURES_CSV_PATH,
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    MODELS_DIR,
    PROJECT_NAME,
    RANDOM_STATE,
    RAW_DATA_DIR,
)
from src.data_loader import build_feature_dataset, generate_demo_dataset


def _build_candidate_models() -> dict[str, Pipeline]:
    """Create candidate sklearn Pipelines (zero data leakage)."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=150,
                        max_depth=4,
                        learning_rate=0.08,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def _extract_feature_importance(pipeline: Pipeline, feature_names: list[str]) -> dict[str, float]:
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        return {}

    total = float(np.sum(raw))
    if total > 0:
        raw = raw / total
    pairs = sorted(zip(feature_names, raw), key=lambda x: x[1], reverse=True)
    return {name: round(float(score), 5) for name, score in pairs}


def _save_benchmark_plots(
    benchmark_results: dict[str, dict[str, Any]],
    best_name: str,
    y_test: pd.Series,
    cal_probs: np.ndarray,
) -> None:
    """Save ROC comparison, Confusion Matrix, and Calibration Curve to reports/benchmarks/."""
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ROC Curves
    plt.figure(figsize=(7, 5))
    for name, m in benchmark_results.items():
        plt.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], label=f"{name} (AUC={m['test_roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("VoxPulse AI — ROC Curves Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(BENCHMARKS_DIR / "roc_curves.png", dpi=150)
    plt.close()

    # 2. Confusion Matrix
    cm = np.array(benchmark_results[best_name]["confusion_matrix"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Healthy", "Pathology"],
        yticklabels=["Healthy", "Pathology"],
    )
    plt.title(f"Confusion Matrix — {best_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(BENCHMARKS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # 3. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, cal_probs, n_bins=5, strategy="uniform")
    plt.figure(figsize=(6, 5))
    plt.plot(prob_pred, prob_true, marker="o", label=f"{best_name} (Calibrated)")
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Clinical Probability Calibration Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(BENCHMARKS_DIR / "calibration_curve.png", dpi=150)
    plt.close()


def run_training(dataset: str = "demo", n_demo_per_class: int = 50) -> dict[str, Any]:
    """Execute the complete zero-leakage CRISP-DM ML lifecycle."""
    if dataset == "demo":
        print(f"[{PROJECT_NAME}] Generating {n_demo_per_class * 2} synthetic sustained-vowel .wav files...")
        generate_demo_dataset(RAW_DATA_DIR, n_per_class=n_demo_per_class)

    print(f"[{PROJECT_NAME}] Extracting acoustic vocal biomarkers (dataset={dataset})...")
    df = build_feature_dataset(dataset=dataset, raw_dir=RAW_DATA_DIR)
    df.to_csv(FEATURES_CSV_PATH, index=False)

    feature_cols = [c for c in df.columns if c not in ("filename", "patient_id", "label")]
    X = df[feature_cols]
    y = df["label"].astype(int)
    groups = df["patient_id"].astype(str)

    # Zero-Leakage Patient-Grouped Train/Test Split (StratifiedGroupKFold)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer_cv.split(X, y, groups))

    train_patients = set(groups.iloc[train_idx])
    test_patients = set(groups.iloc[test_idx])
    assert train_patients.isdisjoint(test_patients), "Patient data leakage detected between Train and Test!"

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    n_splits = min(CV_FOLDS, int(y_train.value_counts().min()), groups_train.nunique())
    cv = StratifiedGroupKFold(n_splits=max(2, n_splits), shuffle=True, random_state=RANDOM_STATE)
    candidates = _build_candidate_models()

    benchmark_results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_score = (-1.0, -1.0)
    best_pipeline: Pipeline | None = None

    for name, pipe in candidates.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, groups=groups_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= CLINICAL_THRESHOLD).astype(int)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, _fn, _tp = cm.ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        recall = float(recall_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob))
        brier = float(brier_score_loss(y_test, y_prob))
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        metrics = {
            "cv_roc_auc_mean": round(float(np.mean(cv_auc)), 4),
            "cv_roc_auc_std": round(float(np.std(cv_auc)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall_sensitivity": round(recall, 4),
            "test_specificity": round(specificity, 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "test_roc_auc": round(roc_auc, 4),
            "brier_score": round(brier, 4),
            "confusion_matrix": cm.tolist(),
            "roc_curve": {
                "fpr": [round(float(x), 4) for x in fpr],
                "tpr": [round(float(x), 4) for x in tpr],
            },
        }
        benchmark_results[name] = metrics
        print(
            f"[{name}] CV AUC: {metrics['cv_roc_auc_mean']:.3f} | "
            f"Test AUC: {metrics['test_roc_auc']:.3f} | "
            f"Recall: {metrics['test_recall_sensitivity']:.3f} | "
            f"Brier: {metrics['brier_score']:.3f}"
        )

        candidate_key = (roc_auc, recall)
        if candidate_key > best_score:
            best_score = candidate_key
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)

    cal_splits = min(3, int(y_train.value_counts().min()))
    calibrated_model = CalibratedClassifierCV(best_pipeline, cv=max(2, cal_splits), method="sigmoid")
    calibrated_model.fit(X_train, y_train)
    cal_probs = calibrated_model.predict_proba(X_test)[:, 1]
    cal_brier = round(float(brier_score_loss(y_test, cal_probs)), 4)

    healthy_means = X_train[y_train == 0].mean().to_dict()
    healthy_stds = X_train[y_train == 0].std().replace(0, 1.0).to_dict()
    feature_importance = _extract_feature_importance(best_pipeline, feature_cols)

    artifact_bundle = {
        "pipeline": calibrated_model,
        "base_pipeline": best_pipeline,
        "model_name": f"{best_name} (Calibrated)",
        "dataset": dataset,
        "clinical_threshold": CLINICAL_THRESHOLD,
        "feature_names": feature_cols,
        "healthy_reference": {
            "mean": {k: float(v) for k, v in healthy_means.items()},
            "std": {k: float(v) for k, v in healthy_stds.items()},
        },
        "feature_importance": feature_importance,
    }
    joblib.dump(artifact_bundle, MODEL_ARTIFACT_PATH)

    summary_payload = {
        "project_name": PROJECT_NAME,
        "dataset": dataset,
        "zero_patient_leakage_verified": True,
        "best_model": best_name,
        "calibrated_brier_score": cal_brier,
        "clinical_threshold": CLINICAL_THRESHOLD,
        "n_samples_total": len(df),
        "n_unique_patients": int(groups.nunique()),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": len(feature_cols),
        "models": benchmark_results,
        "top_features": dict(list(feature_importance.items())[:15]),
    }
    METRICS_ARTIFACT_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Save CSV summary & benchmark plots
    bench_rows = [
        {
            "Model": m_name,
            "CV_ROC_AUC": f"{m['cv_roc_auc_mean']:.4f} +/- {m['cv_roc_auc_std']:.4f}",
            "Test_ROC_AUC": m["test_roc_auc"],
            "Recall_Sensitivity": m["test_recall_sensitivity"],
            "Specificity": m["test_specificity"],
            "F1_Score": m["test_f1"],
            "Brier_Score": m["brier_score"],
        }
        for m_name, m in benchmark_results.items()
    ]
    pd.DataFrame(bench_rows).to_csv(BENCHMARKS_DIR / "benchmark_results.csv", index=False)
    _save_benchmark_plots(benchmark_results, best_name, y_test, cal_probs)

    print(f"\n[{PROJECT_NAME}] Zero patient leakage verified ({len(train_patients)} train / {len(test_patients)} test patients).")
    print(f"Best calibrated model '{best_name}' saved to {MODEL_ARTIFACT_PATH}")
    print(f"Benchmarks & plots saved to {BENCHMARKS_DIR}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoxPulse AI Vocal Biomarkers pipeline.")
    parser.add_argument(
        "--dataset",
        choices=["demo", "voiced"],
        default="demo",
        help="Dataset source: 'voiced' (PhysioNet 208 real recordings) or 'demo' (synthetic).",
    )
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=50,
        help="Samples per class when --dataset demo is selected.",
    )
    args = parser.parse_args()
    run_training(dataset=args.dataset, n_demo_per_class=args.n_per_class)


if __name__ == "__main__":
    main()
