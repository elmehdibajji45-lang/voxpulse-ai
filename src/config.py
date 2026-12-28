"""Central configuration for VoxPulse AI: paths, audio processing, and clinical thresholds."""

from pathlib import Path

PROJECT_NAME = "VoxPulse AI"

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
VOICED_DATA_DIR = RAW_DATA_DIR / "voiced"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
BENCHMARKS_DIR = REPORTS_DIR / "benchmarks"
EXPERT_SYSTEM_DIR = PROJECT_ROOT / "expert_system"
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"

# Artifact paths
MODEL_ARTIFACT_PATH = MODELS_DIR / "voxpulse_calibrated.joblib"
METRICS_ARTIFACT_PATH = BENCHMARKS_DIR / "metrics.json"
FEATURES_CSV_PATH = PROCESSED_DATA_DIR / "vocal_biomarkers_features.csv"
PROLOG_RULES_PATH = EXPERT_SYSTEM_DIR / "clinical_rules.pl"

# Audio processing parameters
SAMPLE_RATE = 22050
TARGET_DURATION_SEC = 3.0
N_MFCC = 13

# Quality Gate thresholds (Innovation 1)
MIN_SNR_DB = 8.0
MAX_CLIPPING_RATIO = 0.02
MIN_ACTIVE_VOICE_RATIO = 0.15

# Clinical Decision & Uncertainty-Aware Abstention (Innovations 2 & 4)
UNCERTAINTY_LOW = 0.40
UNCERTAINTY_HIGH = 0.65
CLINICAL_THRESHOLD = 0.45  # Sensitivity-first threshold

# ML parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

CLASS_LABELS = {0: "Healthy", 1: "Pathology Detected"}
