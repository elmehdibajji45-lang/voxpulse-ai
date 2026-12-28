% ============================================================================
% VoxPulse AI — Système Expert Clinique (Logique des Prédicats / SWI-Prolog)
% ============================================================================
% Dynamic facts asserted per patient from the ML & Signal Processing pipeline:
%   audio_quality(Patient, pass | reject).
%   biomarker_high(Patient, jitter | shimmer | f0_instability).
%   biomarker_low(Patient, hnr).
%   ml_probability(Patient, Prob).          % Float in [0.0, 1.0]
%   symptom(Patient, hoarseness | vocal_fatigue | tremor | duration_over_2w).
% ============================================================================

:- dynamic audio_quality/2.
:- dynamic biomarker_high/2.
:- dynamic biomarker_low/2.
:- dynamic ml_probability/2.
:- dynamic symptom/2.

% --- Rule 1: Audio Quality Gate Rejection ---
triage_decision(P, 'Re-enregistrement requis') :-
    audio_quality(P, reject), !.

% --- Rule 2: Uncertainty-Aware Abstention (40% - 65% Gray Zone) ---
triage_decision(P, 'Refer_Specialist_Uncertain') :-
    audio_quality(P, pass),
    ml_probability(P, Prob),
    Prob >= 0.40,
    Prob < 0.65, !.

% --- Rule 3: Urgent Organic Dysphonia Suspicion (ENT Referral) ---
triage_decision(P, 'Suspicion_Dysphonie_Organique_ORL_Urgent') :-
    audio_quality(P, pass),
    biomarker_high(P, jitter),
    biomarker_high(P, shimmer),
    biomarker_low(P, hnr),
    symptom(P, duration_over_2w), !.

% --- Rule 4: Neurological Vocal Tremor Suspicion ---
triage_decision(P, 'Suspicion_Tremblement_Neurologique') :-
    audio_quality(P, pass),
    biomarker_high(P, f0_instability),
    symptom(P, tremor),
    ml_probability(P, Prob),
    Prob >= 0.45, !.

% --- Rule 5: Probable Functional Dysphonia (Vocal Strain / Fatigue) ---
triage_decision(P, 'Dysphonie_Fonctionnelle_Probable') :-
    audio_quality(P, pass),
    symptom(P, vocal_fatigue),
    (biomarker_high(P, jitter) ; biomarker_high(P, shimmer) ; symptom(P, hoarseness)),
    \+ symptom(P, tremor), !.

% --- Rule 6: Chronic Hoarseness Without Severe Acoustic Collapse ---
triage_decision(P, 'Bilan_ORL_Recommande_Chronique') :-
    audio_quality(P, pass),
    symptom(P, hoarseness),
    symptom(P, duration_over_2w), !.

% --- Rule 7: High ML Risk Fallback When No Specific Symptom Pattern Matched ---
triage_decision(P, 'Evaluation_ORL_Prioritaire_ML') :-
    audio_quality(P, pass),
    ml_probability(P, Prob),
    Prob >= 0.65, !.

% --- Rule 8: Normal Preventive Follow-up ---
triage_decision(P, 'Suivi_Preventif_Normal') :-
    audio_quality(P, pass),
    ml_probability(P, Prob),
    Prob < 0.40,
    \+ biomarker_high(P, jitter),
    \+ biomarker_high(P, shimmer),
    \+ biomarker_high(P, f0_instability), !.

% --- Fallback ---
triage_decision(_, 'Evaluation_Clinique_Standard').

% ============================================================================
% Auditable Symbolic Explanation Rules: explanation(Patient, RuleID, Justification)
% ============================================================================

explanation(P, 'R1_QUALITY_GATE', 'Signal audio rejete (SNR faible, clipping ou silence). Re-enregistrement requis.') :-
    audio_quality(P, reject).

explanation(P, 'R2_UNCERTAINTY_ABSTENTION', 'Probabilite ML dans la zone grise (40%-65%). Abstention et avis specialiste recommandes.') :-
    audio_quality(P, pass),
    ml_probability(P, Prob),
    Prob >= 0.40, Prob < 0.65.

explanation(P, 'R3_ORGANIC_DYSPHONIA', 'Perturbations acoustiques severes (Jitter + Shimmer eleves, HNR bas) avec symptomes > 2 semaines.') :-
    audio_quality(P, pass),
    biomarker_high(P, jitter),
    biomarker_high(P, shimmer),
    biomarker_low(P, hnr),
    symptom(P, duration_over_2w).

explanation(P, 'R4_NEURO_TREMOR', 'Instabilite F0 associee a un tremblement vocal et probabilite ML >= 0.45.') :-
    audio_quality(P, pass),
    biomarker_high(P, f0_instability),
    symptom(P, tremor),
    ml_probability(P, Prob), Prob >= 0.45.

explanation(P, 'R5_FUNCTIONAL_DYSPHONIA', 'Fatigue vocale avec anomalie acoustique moderee sans signe neurologique.') :-
    audio_quality(P, pass),
    symptom(P, vocal_fatigue),
    (biomarker_high(P, jitter) ; biomarker_high(P, shimmer) ; symptom(P, hoarseness)),
    \+ symptom(P, tremor).

explanation(P, 'R6_CHRONIC_HOARSENESS', 'Enrouement persistant > 2 semaines necessitant un examen laryngoscopique.') :-
    audio_quality(P, pass),
    symptom(P, hoarseness),
    symptom(P, duration_over_2w).

explanation(P, 'R7_HIGH_ML_RISK', 'Probabilite ML >= 0.65 sur signal valide: bilan ORL prioritaire.') :-
    audio_quality(P, pass),
    ml_probability(P, Prob), Prob >= 0.65.

explanation(P, 'R8_NORMAL_PREVENTIVE', 'Qualite audio valide, probabilite ML < 0.40 et aucun biomarqueur critique eleve.') :-
    audio_quality(P, pass),
    ml_probability(P, Prob), Prob < 0.40,
    \+ biomarker_high(P, jitter),
    \+ biomarker_high(P, shimmer),
    \+ biomarker_high(P, f0_instability).
