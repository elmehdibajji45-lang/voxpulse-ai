"""Dataset loaders for VoxPulse AI: PhysioNet VOICED (real clinical) and Demo fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.audio_features import extract_features_from_file
from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    SAMPLE_RATE,
    TARGET_DURATION_SEC,
    VOICED_DATA_DIR,
)


def _synthesize_sustained_vowel(
    rng: np.random.Generator,
    is_pathology: bool,
    sr: int = SAMPLE_RATE,
    duration: float = TARGET_DURATION_SEC,
) -> np.ndarray:
    """Synthesize a sustained vowel /a/ with realistic acoustic vocal biomarkers."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    base_f0 = rng.uniform(110.0, 210.0)

    if is_pathology:
        jitter_mod = 0.035 * np.sin(2 * np.pi * rng.uniform(4.0, 8.0) * t) + rng.normal(0, 0.018, size=len(t))
        shimmer_mod = 1.0 + 0.25 * np.sin(2 * np.pi * rng.uniform(3.5, 7.5) * t) + rng.normal(0, 0.08, size=len(t))
        noise_level = rng.uniform(0.14, 0.26)
        n_harmonics = 6
    else:
        jitter_mod = 0.004 * np.sin(2 * np.pi * 4.5 * t) + rng.normal(0, 0.002, size=len(t))
        shimmer_mod = 1.0 + 0.03 * np.sin(2 * np.pi * 4.0 * t) + rng.normal(0, 0.01, size=len(t))
        noise_level = rng.uniform(0.015, 0.045)
        n_harmonics = 10

    inst_freq = base_f0 * (1.0 + jitter_mod)
    phase = 2 * np.pi * np.cumsum(inst_freq) / sr

    signal = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        amp = 1.0 / (k**1.15)
        signal += amp * np.sin(k * phase)

    signal = signal * shimmer_mod
    breath_noise = rng.normal(0, noise_level, size=len(t))
    y = signal + breath_noise

    fade_len = int(0.08 * sr)
    envelope = np.ones_like(y)
    envelope[:fade_len] = np.linspace(0.0, 1.0, fade_len)
    envelope[-fade_len:] = np.linspace(1.0, 0.0, fade_len)
    y = y * envelope

    peak = np.max(np.abs(y))
    if peak > 1e-8:
        y = 0.85 * (y / peak)
    return y.astype(np.float32)


def generate_demo_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    n_per_class: int = 50,
    seed: int = RANDOM_STATE,
) -> tuple[Path, Path]:
    """Generate synthetic healthy and pathology .wav files with patient_id metadata."""
    healthy_dir = raw_dir / "healthy"
    pathology_dir = raw_dir / "pathology"
    healthy_dir.mkdir(parents=True, exist_ok=True)
    pathology_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    meta_rows = []

    for idx in range(n_per_class):
        h_name = f"healthy_{idx + 1:03d}.wav"
        y_h = _synthesize_sustained_vowel(rng, is_pathology=False)
        sf.write(healthy_dir / h_name, y_h, SAMPLE_RATE)
        meta_rows.append({"filename": h_name, "folder": "healthy", "patient_id": f"DEMO_H_{(idx // 2) + 1:03d}", "label": 0})

        p_name = f"pathology_{idx + 1:03d}.wav"
        y_p = _synthesize_sustained_vowel(rng, is_pathology=True)
        sf.write(pathology_dir / p_name, y_p, SAMPLE_RATE)
        meta_rows.append({"filename": p_name, "folder": "pathology", "patient_id": f"DEMO_P_{(idx // 2) + 1:03d}", "label": 1})

    pd.DataFrame(meta_rows).to_csv(raw_dir / "demo_metadata.csv", index=False)
    return healthy_dir, pathology_dir


def download_and_prepare_voiced(voiced_dir: Path = VOICED_DATA_DIR) -> Path:
    """Download/parse the PhysioNet VOICED Database (208 real sustained /a/ recordings)."""
    meta_path = voiced_dir / "voiced_metadata.csv"
    if meta_path.exists() and len(list((voiced_dir / "wav").glob("*.wav"))) >= 150:
        return meta_path

    try:
        import wfdb
    except ImportError as exc:
        raise ImportError("wfdb is required for --dataset voiced. Run: pip install wfdb") from exc

    wav_dir = voiced_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print("[VoxPulse AI] Fetching PhysioNet VOICED Database (https://physionet.org/content/voiced/1.0.0/)...")
    try:
        records = wfdb.get_record_list("voiced")
    except Exception as exc:
        raise ConnectionError(
            "Unable to reach PhysioNet VOICED online. If offline, download the VOICED 1.0.0 archive "
            f"manually into '{voiced_dir}' or run with '--dataset demo'."
        ) from exc

    rows: list[dict] = []
    for rec_name in records:
        try:
            rec = wfdb.rdrecord(rec_name, pn_dir="voiced")
            sig = rec.p_signal[:, 0].astype(np.float32)
            orig_sr = int(rec.fs)

            # Parse diagnosis from comments in WFDB header
            comments_text = " ".join(rec.comments or []).lower()
            is_healthy = "healthy" in comments_text and "hyperkinetic" not in comments_text and "hypokinetic" not in comments_text and "reflux" not in comments_text
            label = 0 if is_healthy else 1

            wav_file = wav_dir / f"{rec_name}.wav"
            sf.write(wav_file, sig, orig_sr)
            rows.append(
                {
                    "filename": wav_file.name,
                    "wav_path": str(wav_file),
                    "patient_id": rec_name,
                    "label": label,
                    "diagnosis_notes": comments_text[:120],
                }
            )
        except Exception:
            continue

    if not rows:
        raise RuntimeError("No records could be parsed from PhysioNet VOICED.")

    df_meta = pd.DataFrame(rows)
    df_meta.to_csv(meta_path, index=False)
    print(f"[VoxPulse AI] Prepared {len(df_meta)} real VOICED recordings in {voiced_dir}")
    return meta_path


def build_feature_dataset(dataset: str = "demo", raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load either 'voiced' (PhysioNet) or 'demo' (.wav) recordings and extract 43 acoustic biomarkers."""
    records: list[dict] = []

    if dataset == "voiced":
        meta_path = download_and_prepare_voiced(VOICED_DATA_DIR)
        df_meta = pd.read_csv(meta_path)
        for _, row in df_meta.iterrows():
            wav_path = Path(row["wav_path"])
            if not wav_path.exists():
                wav_path = VOICED_DATA_DIR / "wav" / row["filename"]
            feats, _, _ = extract_features_from_file(wav_path)
            feats["filename"] = row["filename"]
            feats["patient_id"] = str(row["patient_id"])
            feats["label"] = int(row["label"])
            records.append(feats)
    else:
        meta_file = raw_dir / "demo_metadata.csv"
        patient_map = {}
        if meta_file.exists():
            mdf = pd.read_csv(meta_file)
            patient_map = dict(zip(mdf["filename"], mdf["patient_id"]))

        for folder_name, label in [("healthy", 0), ("pathology", 1)]:
            folder_path = raw_dir / folder_name
            if not folder_path.exists():
                continue
            for wav_path in sorted(folder_path.glob("*.wav")):
                feats, _, _ = extract_features_from_file(wav_path)
                feats["filename"] = wav_path.name
                feats["patient_id"] = str(patient_map.get(wav_path.name, wav_path.stem))
                feats["label"] = label
                records.append(feats)

    if not records:
        raise FileNotFoundError(
            f"No .wav files found for dataset='{dataset}'. Run 'python -m src.train --dataset demo'."
        )

    df = pd.DataFrame(records)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return df
