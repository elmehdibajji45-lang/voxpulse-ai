# Neurological Vocal Tremor & Parkinsonian Dysphonia Screening Guidelines

## 1. Acoustic Signature of Neurological Dysphonia
Neurological conditions affecting laryngeal motor control (such as Parkinson's disease or essential vocal tremor) often manifest early in the voice before gross motor symptoms:
- **F0 Instability / Tremor:** Rhythmic 4–8 Hz modulation of fundamental frequency (`f0_std` elevated) during a sustained `/a/` phonation.
- **Reduced HNR & Monopitch/Monoloudness:** Breathiness from bowed vocal folds combined with altered spectral dynamics.

## 2. Neuro-Symbolic Screening Workflow
When `biomarker_high(Patient, f0_instability)` co-occurs with clinical `symptom(Patient, tremor)` and `ml_probability >= 0.45`:
- The SWI-Prolog expert system triggers **`Suspicion_Tremblement_Neurologique`**.
- **Recommended Next Steps:**
  1. Correlate with neurological history (resting tremor, bradykinesia, rigidity).
  2. Refer to Neurology and ENT for combined videostroboscopy and motor assessment.
  3. Consider Lee Silverman Voice Treatment (LSVT LOUD) if hypokinetic dysphonia is confirmed.

## 3. Safety & Scope Disclaimer
Automated acoustic screening is a **Clinical Decision Support** aid only and does not constitute a standalone medical diagnosis.
