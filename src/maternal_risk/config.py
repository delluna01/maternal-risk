"""Project-wide constants: file paths, target definition and column groups.

The column groups are the core of the leakage control. Every column of the raw
file is assigned to exactly one group, and only some groups are allowed to be
used as model inputs (see ``FEATURE_SETS``).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = ROOT / "data" / "raw" / "maternal_data_FINAL_CLEANED_v5.csv"
FIGURES = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TARGET = "Risk"          # 'high' / 'low'
POSITIVE_LABEL = "high"  # the clinically important class (positive = 1)
ID_COL = "SN"

# ---------------------------------------------------------------------------
# 1. Information that only exists AFTER the delivery  -> never usable
#    (the model is meant to flag risk during antenatal care, not afterwards)
# ---------------------------------------------------------------------------
OUTCOME_COLS = [
    "mode_of_delivery", "still_births", "labour_at_term", "post_term",
    "preterm_labour", "twins_delivery", "number_of_twins",
    "newborn_birth_weight_kg_", "newborn_with_weight_4kg_and_above",
    "gender_of_new_born_child", "new_born_with_complication",
    "immunization_status", "bleeding_during_pregnancy",
    "bleeding_during_delivery", "bleeding_after_delivery",
    "total_antenatal_visits", "other_problems_during_pregnancy",
    # duplicates of this pregnancy's outcomes (found in the permutation-importance audit):
    # labour_at_term_1 == "yes" implies labour_at_term == "yes" in every case
    "labour_at_term_1", "preterm_labour_1",
]

# ---------------------------------------------------------------------------
# 2. Information that only exists LATER in pregnancy (visits 2-8) or after
#    birth (postnatal blocks *_p). The first-visit model must not see it.
# ---------------------------------------------------------------------------
def is_later_visit_col(col: str) -> bool:
    import re
    return bool(re.search(r"_v[2-8]$", col) or re.search(r"^visit_number_\d$", col)
                or re.search(r"_p$", col))

# ---------------------------------------------------------------------------
# 3. Raw date strings: replaced by derived numeric features
# ---------------------------------------------------------------------------
DATE_COLS = ["last_normal_menustration_date", "expected_date_of_delivery",
             "date_of_first_foetal_movement_v1"]

# ---------------------------------------------------------------------------
# 4. Care-process columns at visit 1: what the health worker DID in response
#    to what was found (treatment / counselling / supplements). They are
#    consequences of the clinical assessment, so they may mirror the label.
#    Excluded from the main feature set, tested in an ablation.
# ---------------------------------------------------------------------------
ACTION_COLS = [
    "obstetric_ultrasound_scan_action_v1", "hemoglobin_check_action_v1",
    "urine_albumin_check_action_v1", "hiv_test_action_v1",
    "urine_glucose_check_action_v1", "urine_analysis_action_v1",
    "syphilis_test_action_v1", "blood_grp_check_action_v1",
    "check_blood_rhesus_factor_action_v1", "malaria_rapid_test_action_v1",
    "blood_sugar_action_v1", "mother_not_vaccinated_action_v1",
    "treat_any_problem_observed_v1", "indicate_problem_treated_v1",
    "folic_v1", "iron_and_folic_v1", "calcium_v1",
    "give_intermittent_preventive_treatment_of_malaria_in_gravidity_v1",
    "provide_long_lasting_v1", "teach_danger_signs_during_gravidity_v1",
    "discuss_sti_and_hiv_aids_v1", "birth_and_emergency_plan_v1",
]

# Columns that are constant / empty in the raw file (found during EDA)
DEAD_COLS = ["bp_is_greater_than_140_90_v1", "other_abdominal_palpation_v1",
             "visit_number"]

# ---------------------------------------------------------------------------
# 5. Free-text columns turned into simple flags
# ---------------------------------------------------------------------------
TEXT_FLAG_COLS = {
    "specify_current_pregnancy_problems": "has_current_pregnancy_problem_text",
    "medication_or_other_treatments": "has_medication_text",
    "specify_problems_in_previous_pregnancy_labour_and_puerperium": "has_prev_problem_text",
    "type_of_cognital_malfomation_baby_born_with": "has_malformation_text",
    "specify_allergies": "has_allergy_text",
}

# Measurements recorded as strings that may say 'not_checked'
VITAL_COLS = ["body_temperature_v1", "respiratory_rate_v1", "pulse_rate_v1"]

# Plausible physiological ranges used for error correction
PLAUSIBLE = {
    "hb": (3.0, 20.0),            # g/dL
    "sys_bp": (60, 260), "dia_bp": (30, 160),
    "temp": (34.0, 42.0), "resp": (8, 60), "pulse": (40, 180),
    "weight": (25.0, 150.0),      # kg
    "height": (120.0, 200.0),     # cm
}
