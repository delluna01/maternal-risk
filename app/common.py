"""Shared helpers for all Streamlit pages (data loading, caching, session defaults)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib                                   # noqa: E402
import pandas as pd                             # noqa: E402
import streamlit as st                          # noqa: E402
from sklearn.model_selection import train_test_split   # noqa: E402

from maternal_risk import config as C           # noqa: E402
from maternal_risk.preprocessing import clean_first_visit   # noqa: E402

DISCLAIMER = ("Educational project. The model reproduces a labelling rule in one Tanzanian dataset and is "
              "**not a clinical decision tool**.")

DEFAULT_PREP = dict(strategy="median", scale_lr=True, include_actions=False, include_outcomes=False,
                    drop_hb=False, test_size=0.20, seed=C.RANDOM_STATE)
HB_FEATURES = ["hemoglobin_check_result_v1", "hemoglobin_check_v1", "hb_missing", "anaemia_who"]


def page_setup(title: str, icon: str = "🤰"):
    st.set_page_config(page_title=f"{title} - Maternal risk", page_icon=icon, layout="wide")
    st.title(title)


@st.cache_data(show_spinner="Loading dataset ...")
def load_raw() -> pd.DataFrame:
    return pd.read_csv(C.RAW_DATA, low_memory=False)


@st.cache_data(show_spinner="Cleaning data ...")
def load_clean(include_actions: bool = False, include_outcomes: bool = False):
    X, y, log = clean_first_visit(load_raw(), include_actions=include_actions, include_outcomes=include_outcomes)
    return X, y, log


@st.cache_data(show_spinner=False)
def split(include_actions: bool, include_outcomes: bool, drop_hb: bool, test_size: float, seed: int):
    X, y, _ = load_clean(include_actions, include_outcomes)
    if drop_hb:
        X = X.drop(columns=[c for c in HB_FEATURES if c in X.columns])
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


@st.cache_resource(show_spinner="Loading saved model ...")
def load_final_model():
    """Load the saved model; if the pickle cannot be read in this environment (e.g. XGBoost/Python version
    mismatch), rebuild the same model from its saved hyper-parameters (models/final_params.json)."""
    try:
        return joblib.load(ROOT / "models" / "final_model.joblib")
    except Exception:
        import json
        from xgboost import XGBClassifier
        from maternal_risk.modeling import build_pipeline
        meta = json.loads((ROOT / "models" / "final_params.json").read_text())
        X_train, _, y_train, _ = split(False, False, False, 0.20, C.RANDOM_STATE)
        est = XGBClassifier(**meta["params"], random_state=C.RANDOM_STATE, eval_metric="logloss", n_jobs=1,
                            tree_method="hist", enable_categorical=True)
        pipe = build_pipeline(est, X_train, False, "median").fit(X_train, y_train)
        return {"pipeline": pipe, "name": meta["name"], "threshold_recall95": meta["threshold_recall95"],
                "features": list(X_train.columns)}


@st.cache_data
def load_report(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / name, **kw)


def prep_settings() -> dict:
    """Preprocessing choices made on page 2 (kept in session state)."""
    if "prep" not in st.session_state:
        st.session_state["prep"] = dict(DEFAULT_PREP)
    return st.session_state["prep"]
