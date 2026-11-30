"""Cleaning, feature engineering and scikit-learn preprocessing.

Design rule: everything in ``clean_first_visit`` is a deterministic, row-wise
correction (unit fixes, typo fixes, plausibility ranges). It does not learn any
statistic from the data, so it can safely run BEFORE the train/test split.
Everything that learns from data (imputation values, scaling, category lists)
lives in ``make_preprocessor`` and is fitted on the training fold only.

No row is ever deleted: implausible values become NaN and are imputed later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

TYPO_FIXES = {
    "negastive": "negative", "ngative": "negative", "ye": "yes",
    "not_appicable": "not_applicable", "not_applicable": "not_applicable",
}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _log(log: list, step: str, column: str, n: int, note: str) -> None:
    log.append({"step": step, "column": column, "values_affected": int(n), "note": note})


def select_columns(df: pd.DataFrame, include_actions: bool = False,
                   include_outcomes: bool = False) -> list[str]:
    """Return the raw columns allowed as inputs for a first-visit model."""
    drop = {C.ID_COL, C.TARGET, *C.DATE_COLS, *C.DEAD_COLS}
    if not include_outcomes:
        drop |= set(C.OUTCOME_COLS)
    if not include_actions:
        drop |= set(C.ACTION_COLS)
    cols = []
    for c in df.columns:
        if c in drop:
            continue
        if C.is_later_visit_col(c):   # later visits / postnatal blocks are never used
            continue
        cols.append(c)
    return cols


def _normalise_strings(df: pd.DataFrame, log: list) -> pd.DataFrame:
    obj_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    changed = 0
    for c in obj_cols:
        s = df[c]
        mask = s.notna()
        new = (s[mask].astype(str).str.strip().str.lower()
               .str.replace(r"[\s_]+", "_", regex=True).replace(TYPO_FIXES))
        changed += int((new != s[mask].astype(str)).sum())
        df.loc[mask, c] = new
    _log(log, "text normalisation", "all text columns", changed,
         "strip, lower-case, unify spaces/underscores, fix typos (negastive, ngative, ye, not_appicable)")
    return df


def _to_binary(df: pd.DataFrame, log: list) -> pd.DataFrame:
    n_cols = 0
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        vals = set(df[c].dropna().unique())
        if vals and vals <= {"yes", "no"}:
            df[c] = df[c].map({"yes": 1.0, "no": 0.0})
            n_cols += 1
    _log(log, "binary encoding", f"{n_cols} columns", n_cols, "yes/no -> 1/0 (NaN kept)")
    return df


# ----------------------------------------------------------------------------
# main cleaning function
# ----------------------------------------------------------------------------
def clean_first_visit(raw: pd.DataFrame, include_actions: bool = False,
                      include_outcomes: bool = False):
    """Return (X, y, cleaning_log). ``X`` has the same number of rows as ``raw``."""
    log: list = []
    y = (raw[C.TARGET] == C.POSITIVE_LABEL).astype(int)
    cols = select_columns(raw, include_actions, include_outcomes)
    df = raw[cols].copy()
    _log(log, "column selection", f"{raw.shape[1]} -> {len(cols)} columns", raw.shape[1] - len(cols),
         "removed target, ID, dates, constant columns, post-delivery outcomes, later visits, postnatal blocks"
         + ("" if include_actions else ", clinician-action columns"))

    # --- text -> flags before normalisation touches them -------------------
    for src, flag in C.TEXT_FLAG_COLS.items():
        if src in df.columns:
            s = df[src].astype(str).str.strip().str.lower()
            df[flag] = (~s.isin(["no", "nan", "none", ""])).astype(float)
            df = df.drop(columns=src)
            _log(log, "free text -> flag", src, int(df[flag].sum()), f"replaced by binary {flag}")

    df = _normalise_strings(df, log)
    df = _to_binary(df, log)

    # --- haemoglobin (g/dL): impossible values -> NaN (no unit guessing) ----
    if "hemoglobin_check_result_v1" in df:
        hb = pd.to_numeric(df["hemoglobin_check_result_v1"], errors="coerce")
        lo, hi = C.PLAUSIBLE["hb"]
        bad = hb.notna() & ~hb.between(lo, hi)
        hb[bad] = np.nan
        _log(log, "haemoglobin range", "hemoglobin_check_result_v1", bad.sum(),
             f"values outside {lo}-{hi} g/dL (e.g. 137, 80, 25.5) set to NaN, rows kept; "
             "dividing by 10 was rejected because the unit cannot be verified")
        df["hemoglobin_check_result_v1"] = hb

    # --- blood pressure ----------------------------------------------------
    if "blood_pressure_v1" in df:
        bp = df["blood_pressure_v1"].astype(str).str.extract(r"^(\d{2,3})/(\d{2,3})$").astype(float)
        sys_, dia = bp[0], bp[1]
        unparsable = df["blood_pressure_v1"].notna() & sys_.isna()
        _log(log, "BP parsing", "blood_pressure_v1", unparsable.sum(),
             "'invalid' / 'not_checked' / malformed -> NaN")
        bad = (~sys_.between(*C.PLAUSIBLE["sys_bp"])) | (~dia.between(*C.PLAUSIBLE["dia_bp"])) | (sys_ <= dia)
        bad = bad & sys_.notna()
        sys_[bad] = np.nan; dia[bad] = np.nan
        _log(log, "BP range", "blood_pressure_v1", bad.sum(), "implausible or systolic<=diastolic -> NaN")
        df["systolic_bp"], df["diastolic_bp"] = sys_, dia
        df["pulse_pressure"] = sys_ - dia
        df["mean_arterial_pressure"] = dia + (sys_ - dia) / 3
        df["bp_hypertensive"] = np.where(sys_.isna(), np.nan, ((sys_ >= 140) | (dia >= 90)).astype(float))
        df = df.drop(columns="blood_pressure_v1")

    # --- vitals recorded as text -------------------------------------------
    key = {"body_temperature_v1": "temp", "respiratory_rate_v1": "resp", "pulse_rate_v1": "pulse"}
    for c, k in key.items():
        if c not in df:
            continue
        not_checked = df[c].astype(str).eq("not_checked")
        v = pd.to_numeric(df[c], errors="coerce")
        bad = v.notna() & ~v.between(*C.PLAUSIBLE[k])
        v[bad] = np.nan
        df[c] = v
        df[f"{c}_not_checked"] = not_checked.astype(float)
        _log(log, "vital sign cleaning", c, bad.sum(),
             f"'not_checked' -> NaN + indicator ({int(not_checked.sum())} rows); implausible -> NaN")

    # --- anthropometry -----------------------------------------------------
    for c, k in [("weight_kg", "weight"), ("weight_kg_v1", "weight"), ("height_cm", "height")]:
        if c in df:
            v = pd.to_numeric(df[c], errors="coerce")
            bad = v.notna() & ~v.between(*C.PLAUSIBLE[k])
            v[bad] = np.nan
            df[c] = v
            _log(log, "anthropometry range", c, bad.sum(), f"outside {C.PLAUSIBLE[k]} -> NaN")
    if {"weight_kg", "height_cm"} <= set(df.columns):
        bmi = df["weight_kg"] / (df["height_cm"] / 100) ** 2
        bmi[~bmi.between(12, 60)] = np.nan
        df["bmi"] = bmi

    # --- blood sugar result: numeric or 'negative' -------------------------
    if "blood_sugar_result_v1" in df:
        v = pd.to_numeric(df["blood_sugar_result_v1"], errors="coerce")
        v[~v.between(1, 30)] = np.nan
        df["blood_sugar_result_v1"] = v

    # --- count of miscarriages: 'no' -> 0 ----------------------------------
    if "number_of_miscarriages_or_abortions" in df:
        df["number_of_miscarriages_or_abortions"] = pd.to_numeric(
            df["number_of_miscarriages_or_abortions"].replace({"no": 0}), errors="coerce")

    # --- HIV result: group spelling variants -------------------------------
    if "hiv_test_result_v1" in df:
        df["hiv_test_result_v1"] = df["hiv_test_result_v1"].replace(
            {"both_negative": "negative", "n/r": "not_reported", "pmtct_2": "pmtct"})

    # --- feature engineering -----------------------------------------------
    df = _engineer(df, log)

    return df, y, pd.DataFrame(log)


def _col(df, name, default=0.0):
    return df[name].fillna(0) if name in df else pd.Series(default, index=df.index)


def _engineer(df: pd.DataFrame, log: list) -> pd.DataFrame:
    new = []
    df["adolescent_mother"] = (df["age"] < 18).astype(float); new.append("adolescent_mother")
    df["advanced_maternal_age"] = (df["age"] >= 35).astype(float); new.append("advanced_maternal_age")
    df["grand_multipara"] = (df["no_pregnancy"] >= 5).astype(float); new.append("grand_multipara")
    df["short_stature"] = np.where(df["height_cm"].isna(), np.nan, (df["height_cm"] < 150).astype(float))
    df["underweight"] = np.where(df["bmi"].isna(), np.nan, (df["bmi"] < 18.5).astype(float))
    df["obese"] = np.where(df["bmi"].isna(), np.nan, (df["bmi"] >= 30).astype(float))
    new += ["short_stature", "underweight", "obese", "bmi"]

    if "hemoglobin_check_result_v1" in df:
        hb = df["hemoglobin_check_result_v1"]
        df["hb_missing"] = hb.isna().astype(float)
        df["anaemia_who"] = np.where(hb.isna(), np.nan, (hb < 11).astype(float))  # WHO: <11 g/dL in pregnancy
        new += ["hb_missing", "anaemia_who"]

    chronic = ["heart_problems", "hypertension", "diabetes_mellitus", "liver_diseases", "kidney_diseases",
               "tuberculosis", "sickle_cell_or_haematological_disorders", "asthma", "epilepsy", "hiv"]
    df["n_chronic_conditions"] = sum(_col(df, c) for c in chronic); new.append("n_chronic_conditions")
    prev = ["prior_caesarean_delivery", "prio_forceps_delivery", "prio_vacuum_delivery", "preterm_labour_1",
            "miscarriages_or_abortions", "bleeding_in_previous_pregnancies", "bleeding_in_previous_deliveries",
            "bleeding_in_previous_puerperium", "presence_of_hypertension_in_previous_pregnancies",
            "problems_labour_and_puerperium"]
    df["n_prev_obstetric_complications"] = (
        sum(_col(df, c) for c in prev) + (_col(df, "number_of_prior_pregnancies_with_stillbirths") > 0))
    new.append("n_prev_obstetric_complications")
    life = ["smoking", "use_of_drugs", "tobacco_use", "exposure_to_second_handsmoke",
            "intimate_partner_violence", "gbv_v1", "alcohol_and_drugs_abuse_v1"]
    df["n_psychosocial_risks"] = sum(_col(df, c) for c in life)
    df["use_of_alcohol"] = df["use_of_alcohol"].astype(float) if "use_of_alcohol" in df else 0
    new.append("n_psychosocial_risks")
    _log(log, "feature engineering", ", ".join(new), len(new),
         "age/parity/anthropometry flags, anaemia (WHO), counts of chronic, obstetric and psychosocial risks")
    return df


# ----------------------------------------------------------------------------
# learned preprocessing (fit on training data only)
# ----------------------------------------------------------------------------
def make_preprocessor(X: pd.DataFrame, scale: bool, strategy: str = "median") -> ColumnTransformer:
    """Median/mean imputation (+ missing indicators), optional scaling, one-hot encoding.

    Imputation values, scaling parameters and category lists are learned in
    ``fit`` - inside a Pipeline they are therefore learned from the training
    fold only, which prevents information leaking from validation/test rows.
    """
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_steps = [("impute", SimpleImputer(strategy=strategy, add_indicator=True, keep_empty_features=False))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", Pipeline(num_steps), num_cols), ("cat", cat, cat_cols)],
                             verbose_feature_names_out=False)
