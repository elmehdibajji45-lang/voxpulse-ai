% ============================================================================
% VoxPulse AI — Standalone SWI-Prolog Verification Queries
% Run with: swipl -q -s expert_system/test_queries.pl -g run_all_tests -t halt
% ============================================================================

:- consult('clinical_rules.pl').

clear_patient(P) :-
    retractall(audio_quality(P, _)),
    retractall(biomarker_high(P, _)),
    retractall(biomarker_low(P, _)),
    retractall(ml_probability(P, _)),
    retractall(symptom(P, _)).

run_all_tests :-
    % Test 1: Quality Gate Reject
    clear_patient(p1),
    assertz(audio_quality(p1, reject)),
    assertz(ml_probability(p1, 0.85)),
    triage_decision(p1, D1),
    assertion(D1 == 'Re-enregistrement requis'),

    % Test 2: Uncertainty Gray Zone
    clear_patient(p2),
    assertz(audio_quality(p2, pass)),
    assertz(ml_probability(p2, 0.52)),
    triage_decision(p2, D2),
    assertion(D2 == 'Refer_Specialist_Uncertain'),

    % Test 3: Urgent Organic Dysphonia
    clear_patient(p3),
    assertz(audio_quality(p3, pass)),
    assertz(ml_probability(p3, 0.88)),
    assertz(biomarker_high(p3, jitter)),
    assertz(biomarker_high(p3, shimmer)),
    assertz(biomarker_low(p3, hnr)),
    assertz(symptom(p3, duration_over_2w)),
    triage_decision(p3, D3),
    assertion(D3 == 'Suspicion_Dysphonie_Organique_ORL_Urgent'),

    % Test 4: Neurological Tremor
    clear_patient(p4),
    assertz(audio_quality(p4, pass)),
    assertz(ml_probability(p4, 0.72)),
    assertz(biomarker_high(p4, f0_instability)),
    assertz(symptom(p4, tremor)),
    triage_decision(p4, D4),
    assertion(D4 == 'Suspicion_Tremblement_Neurologique'),

    % Test 5: Functional Dysphonia
    clear_patient(p5),
    assertz(audio_quality(p5, pass)),
    assertz(ml_probability(p5, 0.30)),
    assertz(symptom(p5, vocal_fatigue)),
    assertz(biomarker_high(p5, jitter)),
    triage_decision(p5, D5),
    assertion(D5 == 'Dysphonie_Fonctionnelle_Probable'),

    % Test 6: Normal Preventive Follow-up
    clear_patient(p6),
    assertz(audio_quality(p6, pass)),
    assertz(ml_probability(p6, 0.12)),
    triage_decision(p6, D6),
    assertion(D6 == 'Suivi_Preventif_Normal'),

    writeln('ALL SWI-PROLOG CLINICAL TRIAGE TESTS PASSED!').
