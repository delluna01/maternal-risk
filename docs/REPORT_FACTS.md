# Facts for the report (all produced by the notebook; see `reports/*.csv`)

## Dataset
- 7,982 women, 681 columns, no duplicate rows or IDs. Target `Risk`: 5,015 high (62.8 %), 2,967 low (37.2 %).
- 210 columns > 95 % empty, 73 constant columns (7 entirely empty). Visit 1 and baseline almost complete; later visits mostly empty.

## The `Risk` label (key discussion point)
- Hb < 12 g/dL -> 4,155 of 4,155 women are `high`; lowest Hb among `low` women is exactly 12.0 g/dL.
  12 g/dL is the WHO non-pregnant anaemia cut-off (pregnancy: 11 g/dL, which would give 2,525 / 2,525 high).
- Among 3,827 women with Hb >= 12 or no usable Hb, 860 are `high`: 228 explained by a condition known at visit 1
  (previous caesarean, alcohol/drugs, IPV, HIV, smoking, asthma, sickle-cell, heart disease, diabetes), 393 **only** by a post-delivery
  outcome (twin delivery, birth weight >= 4 kg, bleeding), 239 by no listed flag.
- No `low` woman has any of the listed flags. => label is largely rule-based and partly defined by outcomes known only after birth.
- 19 impossible Hb values (21-137); 12 of the 15 values between 50 and 137 belong to `low` women, so the rule was applied to the raw number.
  They are set to missing, not "fixed" by dividing by 10.
- Not-measured artefact: only 28 % of women with no Hb result are `high` vs 66 % of tested women (no value => rule cannot fire).

## Leakage handling
- Allowed: baseline history + visit-1 examination and lab results (119 features after engineering).
- Excluded: 17 post-delivery outcome columns, later visits 2-8 and postnatal blocks, 22 clinician-action columns, raw dates, constant columns.
- Ablation (test ROC-AUC, Random Forest / Logistic Regression): valid S1 0.973 / 0.953; without Hb 0.791 / 0.783; + actions 0.971 / 0.953;
  + delivery outcomes (invalid) 0.996 / 0.990.

## Cleaning (no rows removed)
- 19 Hb values, 93 unparsable + 19 implausible BP values, 7 resp. rate, 5 pulse, 14 weight values set to missing.
- Median imputation inside the Pipeline with missing indicators; mean vs median CV ROC-AUC identical (0.951).

## Models (5-fold stratified CV on 80 % training set, test = 20 %)
| Model | CV ROC-AUC |
|---|---|
| Logistic Regression | 0.953 |
| Decision Tree | 0.963 |
| Random Forest | 0.978 |
| XGBoost | 0.977 |

Final model: **XGBoost** (within 0.002 CV AUC of the best, higher out-of-fold specificity at 95 % recall).
Test: ROC-AUC 0.976 (95 % bootstrap CI in `auc_bootstrap_ci.csv`), PR-AUC 0.989; at threshold 0.5 recall 0.913 / specificity 0.997;
at the recall >= 95 % threshold (0.25) recall 0.950 / specificity 0.877. Single rule Hb < 12: recall 0.835 / specificity 1.000.

## Bias audit (final model, recall-oriented threshold)
- No Hb result: recall 0.882, false-positive rate 0.322, AUC 0.886 vs Hb measured: 0.953 / 0.087 / 0.980.
- Age 35+: false-positive rate 0.221 (vs 0.101-0.112 for younger women). Obese women have the lowest recall among BMI groups (0.930 vs 0.985 for underweight).
- District, ethnicity, income are not in the file: fairness across them cannot be assessed.
