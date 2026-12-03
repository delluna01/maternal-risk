import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from common import DEFAULT_PREP, HB_FEATURES, load_clean, load_raw, page_setup, prep_settings, split
from maternal_risk import config as C

page_setup("2 - Preprocessing choices", "🧹")
st.markdown("""
Pick how the data is prepared. The choices are stored for the **Models** and **Evaluation** pages.
Deterministic corrections (typos, impossible values) run before the split and learn nothing from the data; imputation, scaling and
one-hot encoding are fitted on training data only, inside a scikit-learn `Pipeline`, so no information leaks from the test set.
""")
p = prep_settings()

left, right = st.columns(2)
with left:
    st.subheader("Missing values and scaling")
    p["strategy"] = st.radio("Numeric imputation", ["median", "mean"], index=["median", "mean"].index(p["strategy"]), horizontal=True,
                             help="Median is robust to outliers. Missing-value indicator columns are always added.")
    p["scale_lr"] = st.checkbox("Standardise numeric features (Logistic Regression only)", value=p["scale_lr"],
                                help="Tree-based models are scale-invariant, so scaling is applied only where it matters.")
    p["test_size"] = st.slider("Test-set share", 0.10, 0.40, float(p["test_size"]), 0.05)
    p["seed"] = int(st.number_input("Random seed", value=int(p["seed"]), step=1))
with right:
    st.subheader("Which feature groups may the model see?")
    p["include_actions"] = st.checkbox("Clinician actions at visit 1 (treatment, supplements, counselling)", value=p["include_actions"],
                                       help="Consequences of the clinical assessment, so they may mirror the label.")
    p["drop_hb"] = st.checkbox("Remove all haemoglobin features", value=p["drop_hb"],
                               help="Shows how much of the performance depends on one measurement.")
    p["include_outcomes"] = st.checkbox("Post-delivery outcomes (LEAKAGE)", value=p["include_outcomes"],
                                        help="Twin delivery, birth weight, bleeding after delivery ... only known after birth.")
    if p["include_outcomes"]:
        st.error("Leakage switched on: these columns are not available when a first-visit screening decision is made. "
                 "Scores will look better than they can be in practice. Use only to demonstrate the effect.")
if st.button("Reset to defaults"):
    st.session_state["prep"] = dict(DEFAULT_PREP)
    st.rerun()

X, y, log = load_clean(p["include_actions"], p["include_outcomes"])
if p["drop_hb"]:
    X = X.drop(columns=[c for c in HB_FEATURES if c in X.columns])
raw = load_raw()
X_train, X_test, y_train, y_test = split(p["include_actions"], p["include_outcomes"], p["drop_hb"], p["test_size"], p["seed"])

st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows kept", f"{len(X):,}", delta=f"{len(X) - len(raw)} removed", delta_color="off")
c2.metric("Features", X.shape[1])
c3.metric("Train / test", f"{len(X_train):,} / {len(X_test):,}")
c4.metric("High share (train / test)", f"{y_train.mean():.1%} / {y_test.mean():.1%}")

t1, t2, t3 = st.tabs(["Cleaning log", "Remaining missing values", "Feature groups"])
with t1:
    st.dataframe(log, width="stretch", hide_index=True)
    st.caption("No row is ever deleted: impossible values become missing and are imputed inside the pipeline.")
with t2:
    miss = X_train.isna().mean().sort_values(ascending=False)
    st.write(f"{int((miss > 0).sum())} of {X.shape[1]} features have missing values in the training set (handled by the pipeline).")
    st.dataframe(miss.head(20).rename("share missing").to_frame().style.format("{:.1%}"), width="stretch")
with t3:
    from maternal_risk.preprocessing import select_columns
    groups = {
        "Allowed baseline + visit-1 columns": len(select_columns(raw, p["include_actions"], p["include_outcomes"])),
        "Excluded: post-delivery outcomes" + (" (INCLUDED)" if p["include_outcomes"] else ""): len(C.OUTCOME_COLS),
        "Excluded: clinician actions" + (" (INCLUDED)" if p["include_actions"] else ""): len(C.ACTION_COLS),
        "Excluded: later visits and postnatal blocks": sum(C.is_later_visit_col(c) for c in raw.columns),
        "Excluded: raw dates": len(C.DATE_COLS),
        "Excluded: constant / empty": len(C.DEAD_COLS),
    }
    st.dataframe(pd.Series(groups, name="raw columns").to_frame(), width="stretch")
    st.dataframe(pd.DataFrame({"feature": X.columns, "type": [str(t) for t in X.dtypes]}), width="stretch", hide_index=True, height=300)
st.success("Settings saved. Continue to the **Models** page.")
