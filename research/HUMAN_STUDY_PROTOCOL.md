# AuraResolve / AuraGen Human-Subject Research Protocol

> **Ethics & Status Notice:** No human participants have been enrolled yet (`verified_real_human_records = 0`). **No IRB/ethics committee approval has been obtained or is claimed.** This document provides the ready-to-submit protocol for future formal ethics review.

## 1. Study Objectives & Hypotheses
- **Primary Objective:** Evaluate whether AuraResolve's personalized, closed-loop self-healing UI reduces task completion time, validation errors, and perceived cognitive workload (NASA-TLX) relative to static and non-personalized adaptive baselines during insurance proposal onboarding.
- **H1:** Adaptive conditions (`B`, `C`, `D`) achieve higher task completion rates and fewer validation errors than `A_static`.
- **H2:** Personalized self-healing (`D_personalized_self_healing`) achieves lower Raw NASA-TLX workload and higher user satisfaction than `B_rule_based`.
- **H3:** False-positive intervention rates during calm reading tasks remain `< 5%`.

## 2. Experimental Design (Balanced 4×4 Latin Square)
Within-subjects counterbalanced design implemented in `study.py` (`LATIN_SQUARE_4`, randomized minimum-count slot allocation via `secrets.choice`):
1. `A_static`: Standard 5-section proposal form without adaptive intervention.
2. `B_rule_based`: Fixed friction-category → strategy rule table.
3. `C_ollama_adaptive`: Local Ollama JSON-schema diagnosis + adaptive transformation.
4. `D_personalized_self_healing`: Preference-aware LinUCB contextual bandit + RAG retrieval + closed-loop rollback.

**Standardized Fictional Scenarios (zero real PII):**
- `S1_policy_format`: Coverage effective date + tenure selection with date-format constraint.
- `S2_contact_pin`: Residential address + 6-digit Indian PIN code validation.
- `S3_kyc_pan`: KYC document type selection + PAN format entry (`ABCDE1234F`).
- `S4_calm_reading`: Deliberate policy-summary reading check (verifies anti-nag suppression).

## 3. Sample Size Justification (Power Analysis)
For a paired two-sided Wilcoxon signed-rank / repeated-measures comparison across conditions assuming a medium effect size ($d = 0.50$), significance level $\alpha = 0.05$, and statistical power $1 - \beta = 0.80$:
- Unadjusted paired t-test benchmark requires **$N \approx 34$ participants** ($N \approx 36$–$40$ recommended after rounding up to multiples of 4 for exact Latin-Square balance and allowing ~15% attrition).

## 4. Informed Consent Form Template
> **Study Title:** Evaluating Cognitive-Aware Adaptive User Interfaces for Digital Onboarding  
> **Voluntary Participation:** Participation is strictly voluntary. You may withdraw at any time via `POST /api/study/withdraw` with immediate deletion of your study records (`delete_records=true`).  
> **Data Privacy:** Only fictional form values may be entered. Anonymous participant codes (e.g., `P001`) are used; `export_anonymized_study_data()` strips `participant_code` and raw questionnaire payloads before export.  
> **Risk Statement:** Minimal risk, comparable to routine web form completion. AuraResolve estimates behavioral friction—it **does not** measure emotional or psychological states.  
> **Consent Check:** `[ ] I have read this statement and consent to participate.`

## 5. Experiment Procedure
1. **Onboarding (2 min):** Obtain consent (`POST /api/study/enroll`) → system assigns counterbalanced sequence.
2. **Preference Setup (1 min):** Participant optionally sets layout, workflow, explanation length, accessibility, and AI-assistance preferences (`POST /api/preferences`).
3. **Counterbalanced Tasks (4 × 4 min):** Complete S1–S4 under each assigned condition; system records completion time, errors, interventions shown/accepted/rejected, and resolution via `POST /api/study/trial`.
4. **Post-Condition Survey (4 × 2 min):** Administer 6-item Raw NASA-TLX (Mental, Physical, Temporal, Performance, Effort, Frustration; 0–100) and 1–5 satisfaction rating.
5. **Debrief (2 min):** Confirm withdrawal option and export anonymized JSON (`GET /api/study/export?includeSimulated=false`).

## 6. Data Dictionary (`study_trials`)
| Field | Type | Description |
|---|---|---|
| `trial_id` | str | Unique random trial ID (`tr-...`) |
| `condition` | enum | `A_static`, `B_rule_based`, `C_ollama_adaptive`, `D_personalized_self_healing` |
| `scenario_id` | str | Standardized task ID (`S1`..`S4`) |
| `completion_time_s` | float | Elapsed task time in seconds |
| `completed` | int (0/1) | Whether task reached valid completion |
| `validation_errors` | int | Total validation failures triggered |
| `interventions_shown / accepted / rejected` | int | Mixed-initiative interaction counts |
| `problem_resolved` | int (0/1) | Whether friction stopped after adaptation |
| `satisfaction_1_to_5` | int | Post-task subjective satisfaction |
| `raw_nasa_tlx` | float | Unweighted mean of 6 NASA-TLX subscales (0–100) |
| `is_simulated` | int (0/1) | Hard isolation flag (`0` = real human only) |

## 7. Statistical Analysis Plan
- **Primary comparisons:** Friedman omnibus test across 4 conditions, followed by Holm-Bonferroni–corrected pairwise Wilcoxon signed-rank tests (two-sided, $\alpha = 0.05$).
- **Effect sizes & uncertainty:** Report Hodges-Lehmann / rank-biserial correlation and 95% participant-cluster bootstrap confidence intervals.
- **No leakage / strict separation:** All real-human analyses run exclusively on `includeSimulated=false`.

## 8. Limitations
- Convenience university sampling may not generalize to older or low-literacy insurance applicants.
- Lab tasks use fictional data rather than high-stakes real financial transactions.
- Current evidence prior to running this protocol is strictly simulation-based.
