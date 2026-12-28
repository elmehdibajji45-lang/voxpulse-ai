# ENT Clinic Triage SOP & Dysphonia Referral Criteria

## 1. Urgent ENT Referral Criteria (Red Flags)
According to clinical otolaryngology guidelines, any patient presenting with **hoarseness or dysphonia lasting more than 2 weeks (`duration_over_2w`)** without an acute upper respiratory infection must be referred for **laryngoscopy (nasofibroscopy)** to rule out organic laryngeal lesions (nodules, polyps, leukoplakia, or malignancy).

## 2. Clinic Triage Categories (VoxPulse Symbolic Rules)
- **Audio Quality Rejection (`Re-enregistrement requis`):** Recordings with `SNR < 8.0 dB`, clipping `> 2%`, or insufficient vocal activity (`< 15%`) must never be used for clinical triage. Re-record in a quiet room.
- **Uncertainty Gray Zone (`Refer_Specialist_Uncertain`):** Calibrated ML probabilities between `40%` and `65%` require specialist human-in-the-loop review.
- **Organic Dysphonia Suspicion (`Suspicion_Dysphonie_Organique_ORL_Urgent`):** High Jitter + High Shimmer + Low HNR + symptoms `> 2 weeks` $\rightarrow$ schedule urgent ENT laryngoscopy within 7 days.
- **Functional Dysphonia (`Dysphonie_Fonctionnelle_Probable`):** Vocal fatigue with mild/moderate acoustic perturbation and no neurological tremor $\rightarrow$ recommend vocal rest, hydration, and speech therapy (orthophonie) evaluation.

## 3. Vocal Hygiene Protocol
1. Maintain systemic hydration (1.5–2 L water/day); avoid excessive caffeine and alcohol.
2. Avoid throat clearing, whispering, and shouting during acute vocal fatigue.
3. Use humidification in dry environments and schedule voice rest intervals for professional voice users.
