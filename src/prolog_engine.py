"""Neuro-Symbolic Clinical Triage Engine: SWI-Prolog (swipl) with Horn-Clause Python fallback."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.config import PROLOG_RULES_PATH


def build_patient_facts(
    patient_id: str,
    quality_passed: bool,
    ml_prob: float,
    features: dict[str, float],
    symptoms: list[str],
    healthy_ref: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Translate ML/Signal Processing outputs + symptoms into formal Prolog facts."""
    pid = patient_id.lower().replace("-", "_").replace(" ", "_")
    quality_status = "pass" if quality_passed else "reject"

    # Determine abnormal biomarkers (using > 1.5 sigma vs healthy ref, or clinical thresholds)
    means = (healthy_ref or {}).get("mean", {})
    stds = (healthy_ref or {}).get("std", {})

    def _is_high(key: str, fallback_thresh: float) -> bool:
        val = float(features.get(key, 0.0))
        if key in means and key in stds and stds[key] > 1e-8:
            return (val - means[key]) / stds[key] > 1.5
        return val > fallback_thresh

    def _is_low(key: str, fallback_thresh: float) -> bool:
        val = float(features.get(key, 0.0))
        if key in means and key in stds and stds[key] > 1e-8:
            return (val - means[key]) / stds[key] < -1.5
        return val < fallback_thresh

    high_biomarkers: list[str] = []
    if _is_high("jitter_rel", 0.025):
        high_biomarkers.append("jitter")
    if _is_high("shimmer_rel", 0.12):
        high_biomarkers.append("shimmer")
    if _is_high("f0_std", 25.0):
        high_biomarkers.append("f0_instability")

    low_biomarkers: list[str] = []
    if _is_low("hnr_db", 8.0):
        low_biomarkers.append("hnr")

    fact_lines = [
        f"audio_quality({pid}, {quality_status}).",
        f"ml_probability({pid}, {ml_prob:.4f}).",
    ]
    for hb in high_biomarkers:
        fact_lines.append(f"biomarker_high({pid}, {hb}).")
    for lb in low_biomarkers:
        fact_lines.append(f"biomarker_low({pid}, {lb}).")
    for sym in symptoms:
        fact_lines.append(f"symptom({pid}, {sym}).")

    return {
        "patient_id": pid,
        "quality_status": quality_status,
        "ml_probability": round(float(ml_prob), 4),
        "high_biomarkers": high_biomarkers,
        "low_biomarkers": low_biomarkers,
        "symptoms": list(symptoms),
        "prolog_facts": fact_lines,
    }


def _evaluate_python_horn_fallback(facts: dict[str, Any]) -> dict[str, Any]:
    """Exact Horn-clause mirror of expert_system/clinical_rules.pl when swipl is absent."""
    q_pass = facts["quality_status"] == "pass"
    prob = facts["ml_probability"]
    hb = set(facts["high_biomarkers"])
    lb = set(facts["low_biomarkers"])
    sym = set(facts["symptoms"])

    explanations: list[dict[str, str]] = []

    if not q_pass:
        explanations.append(
            {
                "rule_id": "R1_QUALITY_GATE",
                "justification": "Signal audio rejete (SNR faible, clipping ou silence). Re-enregistrement requis.",
            }
        )
    if q_pass and 0.40 <= prob < 0.65:
        explanations.append(
            {
                "rule_id": "R2_UNCERTAINTY_ABSTENTION",
                "justification": "Probabilite ML dans la zone grise (40%-65%). Abstention et avis specialiste recommandes.",
            }
        )
    if q_pass and {"jitter", "shimmer"}.issubset(hb) and "hnr" in lb and "duration_over_2w" in sym:
        explanations.append(
            {
                "rule_id": "R3_ORGANIC_DYSPHONIA",
                "justification": "Perturbations acoustiques severes (Jitter + Shimmer eleves, HNR bas) avec symptomes > 2 semaines.",
            }
        )
    if q_pass and "f0_instability" in hb and "tremor" in sym and prob >= 0.45:
        explanations.append(
            {
                "rule_id": "R4_NEURO_TREMOR",
                "justification": "Instabilite F0 associee a un tremblement vocal et probabilite ML >= 0.45.",
            }
        )
    if q_pass and "vocal_fatigue" in sym and ({"jitter", "shimmer"} & hb or "hoarseness" in sym) and "tremor" not in sym:
        explanations.append(
            {
                "rule_id": "R5_FUNCTIONAL_DYSPHONIA",
                "justification": "Fatigue vocale avec anomalie acoustique moderee sans signe neurologique.",
            }
        )
    if q_pass and "hoarseness" in sym and "duration_over_2w" in sym:
        explanations.append(
            {
                "rule_id": "R6_CHRONIC_HOARSENESS",
                "justification": "Enrouement persistant > 2 semaines necessitant un examen laryngoscopique.",
            }
        )
    if q_pass and prob >= 0.65:
        explanations.append(
            {
                "rule_id": "R7_HIGH_ML_RISK",
                "justification": "Probabilite ML >= 0.65 sur signal valide: bilan ORL prioritaire.",
            }
        )
    if q_pass and prob < 0.40 and not ({"jitter", "shimmer", "f0_instability"} & hb):
        explanations.append(
            {
                "rule_id": "R8_NORMAL_PREVENTIVE",
                "justification": "Qualite audio valide, probabilite ML < 0.40 et aucun biomarqueur critique eleve.",
            }
        )

    # Ordered cut (!) priority matching clinical_rules.pl
    if not q_pass:
        verdict = "Re-enregistrement requis"
    elif 0.40 <= prob < 0.65:
        verdict = "Refer_Specialist_Uncertain"
    elif {"jitter", "shimmer"}.issubset(hb) and "hnr" in lb and "duration_over_2w" in sym:
        verdict = "Suspicion_Dysphonie_Organique_ORL_Urgent"
    elif "f0_instability" in hb and "tremor" in sym and prob >= 0.45:
        verdict = "Suspicion_Tremblement_Neurologique"
    elif "vocal_fatigue" in sym and ({"jitter", "shimmer"} & hb or "hoarseness" in sym) and "tremor" not in sym:
        verdict = "Dysphonie_Fonctionnelle_Probable"
    elif "hoarseness" in sym and "duration_over_2w" in sym:
        verdict = "Bilan_ORL_Recommande_Chronique"
    elif prob >= 0.65:
        verdict = "Evaluation_ORL_Prioritaire_ML"
    elif prob < 0.40 and not ({"jitter", "shimmer", "f0_instability"} & hb):
        verdict = "Suivi_Preventif_Normal"
    else:
        verdict = "Evaluation_Clinique_Standard"

    return {
        "verdict": verdict,
        "explanations": explanations,
        "engine_backend": "Python Horn-Clause Fallback (swipl not on PATH)",
    }


def run_prolog_triage(
    facts: dict[str, Any],
    rules_path: Path = PROLOG_RULES_PATH,
) -> dict[str, Any]:
    """Execute clinical triage rules via SWI-Prolog (swipl) or pure-Python fallback."""
    swipl_bin = shutil.which("swipl")
    if swipl_bin and rules_path.exists():
        pid = facts["patient_id"]
        with tempfile.NamedTemporaryFile("w", suffix=".pl", delete=False, encoding="utf-8") as tmp:
            tmp.write(f":- consult('{rules_path.as_posix()}').\n")
            for line in facts["prolog_facts"]:
                tmp.write(f":- assertz({line[:-1]}).\n")
            tmp.write(
                f"run_query :- triage_decision({pid}, D), write('VERDICT='), writeln(D), "
                f"forall(explanation({pid}, R, J), (write('EXPL='), write(R), write('|'), writeln(J))), halt.\n"
            )
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [swipl_bin, "-q", "-s", str(tmp_path), "-g", "run_query"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and "VERDICT=" in proc.stdout:
                verdict = ""
                explanations: list[dict[str, str]] = []
                for line in proc.stdout.splitlines():
                    if line.startswith("VERDICT="):
                        verdict = line.split("=", 1)[1].strip()
                    elif line.startswith("EXPL="):
                        rule_id, just = line.split("=", 1)[1].split("|", 1)
                        explanations.append({"rule_id": rule_id.strip(), "justification": just.strip()})
                return {
                    "verdict": verdict,
                    "explanations": explanations,
                    "engine_backend": "SWI-Prolog (swipl)",
                    "facts": facts,
                }
        finally:
            tmp_path.unlink(missing_ok=True)

    fallback = _evaluate_python_horn_fallback(facts)
    fallback["facts"] = facts
    return fallback
