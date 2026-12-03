import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from common import load_clean, load_raw, page_setup
from maternal_risk import config as C

page_setup("1 - Data Exploration", "📊")
raw = load_raw()
PAL = {"low": "#4c9f70", "high": "#c8553d"}

# ------------------------------------------------------------------ sidebar filters
st.sidebar.header("Filters")
age_lo, age_hi = st.sidebar.slider("Age", int(raw.age.min()), int(raw.age.max()), (int(raw.age.min()), int(raw.age.max())))
hb_filter = st.sidebar.radio("Haemoglobin result", ["all", "measured", "not measured"], horizontal=True)
view = raw[raw.age.between(age_lo, age_hi)].copy()
view["hb_clean"] = view["hemoglobin_check_result_v1"].where(lambda s: s.between(3, 20))
if hb_filter == "measured":
    view = view[view.hemoglobin_check_result_v1.notna()]
elif hb_filter == "not measured":
    view = view[view.hemoglobin_check_result_v1.isna()]
st.sidebar.caption(f"{len(view):,} of {len(raw):,} women selected")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "Missing values", "Distributions", "Correlation", "Label audit (Hb)"])

# ------------------------------------------------------------------ overview
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected women", f"{len(view):,}")
    c2.metric("High-risk share", f"{(view[C.TARGET] == 'high').mean():.1%}" if len(view) else "-")
    c3.metric("Columns", raw.shape[1])
    st.markdown("**Why:** size, class balance and structure decide which metrics make sense (the classes are imbalanced, so accuracy alone misleads).")
    kinds = raw.dtypes.map(lambda d: "numeric" if pd.api.types.is_numeric_dtype(d) else "text").value_counts()
    left, right = st.columns([1, 2])
    with left:
        st.bar_chart(view[C.TARGET].value_counts())
        st.dataframe(kinds.rename("columns"))
    with right:
        cols = ["age", "no_pregnancy", "duration_of_pregnancy_weeks_", "height_cm", "weight_kg", "hb_clean"]
        st.dataframe(view[cols].agg(["count", "mean", "median", "var", "std", "min", "max"]).T.round(2), width="stretch")
        st.caption("Raw haemoglobin and `weight_kg_v1` contain impossible entries (e.g. Hb 137); `hb_clean` shows Hb with values outside 3-20 removed.")

# ------------------------------------------------------------------ missing
with tab2:
    st.markdown("**Why:** 681 columns, but visits are optional - mostly-empty blocks cannot be relied on.")
    import re

    def block(c):
        m = re.search(r"_v(\d)$", c) or re.search(r"visit_number_(\d)$", c)
        if m:
            return f"visit {m.group(1)}"
        return "postnatal (_p)" if c.endswith("_p") else "baseline / outcome"

    miss = raw.isna().mean()
    by_block = miss.groupby(miss.index.map(block)).mean().sort_index()
    st.bar_chart(by_block.rename("mean share missing"))
    bands = pd.cut(miss, [-.001, 0, .05, .5, .95, 1.0], labels=["0 %", "0-5 %", "5-50 %", "50-95 %", ">95 %"]).value_counts().sort_index()
    st.dataframe(bands.rename("number of columns").to_frame().T, width="stretch")
    n = st.slider("Show the N most-missing columns", 5, 40, 15)
    st.dataframe(miss.sort_values(ascending=False).head(n).rename("share missing").to_frame().style.format("{:.1%}"), width="stretch")

# ------------------------------------------------------------------ distributions
with tab3:
    num_cols = ["age", "no_pregnancy", "duration_of_pregnancy_weeks_", "height_cm", "weight_kg", "hb_clean",
                "number_of_prior_deliveries", "number_of_living_children_and_birth_weight"]
    col = st.selectbox("Variable", num_cols, index=5)
    kind = st.radio("Plot", ["histogram", "box plot"], horizontal=True)
    bins = st.slider("Bins", 10, 60, 30) if kind == "histogram" else None
    d = view[[col, C.TARGET]].dropna()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    if kind == "histogram":
        sns.histplot(data=d, x=col, hue=C.TARGET, bins=bins, stat="density", common_norm=False, element="step", palette=PAL, ax=ax)
        if col == "hb_clean":
            ax.axvline(12, ls="--", c="k", lw=1)
    else:
        sns.boxplot(data=d, x=C.TARGET, y=col, order=["low", "high"], palette=PAL, ax=ax)
    st.pyplot(fig)
    st.caption("Dashed line: 12 g/dL. To its left only high-risk women appear - see the label audit tab.")

# ------------------------------------------------------------------ correlation
with tab4:
    st.markdown("**Why:** shows redundant predictors (matters for linear models) and which variables relate to the target. "
                "Computed on the cleaned values (no rows removed).")
    X, y, _ = load_clean()
    corr_cols = ["age", "no_pregnancy", "number_of_prior_deliveries", "duration_of_pregnancy_weeks_", "bmi", "height_cm", "weight_kg",
                 "hemoglobin_check_result_v1", "systolic_bp", "diastolic_bp", "pulse_rate_v1", "respiratory_rate_v1", "body_temperature_v1",
                 "n_chronic_conditions", "n_prev_obstetric_complications", "n_psychosocial_risks", "anaemia_who", "bp_hypertensive",
                 "prior_caesarean_delivery", "hiv"]
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True)
    cm = X[corr_cols].assign(Risk_high=y).corr(method=method)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": .7})
    st.pyplot(fig)
    st.dataframe(cm["Risk_high"].drop("Risk_high").sort_values(key=abs, ascending=False).head(8).rename("correlation with Risk=high").to_frame())

# ------------------------------------------------------------------ label audit
with tab5:
    st.markdown("""
**Why this matters:** the dataset does not say how `Risk` was assigned, so the label is audited. If it is a rule, a model mostly rediscovers the rule.
""")
    hb = raw["hemoglobin_check_result_v1"].where(lambda s: s <= 20)
    bands = pd.cut(hb, [0, 7, 9, 10, 11, 11.5, 12, 13, 20], right=False)
    tab = pd.crosstab(bands, raw[C.TARGET])
    tab["share_high"] = tab["high"] / tab.sum(axis=1)
    st.dataframe(tab.style.format({"share_high": "{:.1%}"}), width="stretch")
    below = raw[hb < 12][C.TARGET].value_counts()
    st.success(f"Hb < 12 g/dL: {int(below.get('high', 0)):,} high, {int(below.get('low', 0))} low. "
               f"Lowest Hb among low-risk women: {hb[raw[C.TARGET] == 'low'].min():.1f} g/dL.")
    st.markdown("**Not-measured artefact** - share labelled *high* when a measurement is missing or 'not checked':")
    art = pd.DataFrame({
        "Hb not measured": raw["hemoglobin_check_result_v1"].isna(),
        "pulse not checked": raw["pulse_rate_v1"].astype(str).str.lower().eq("not_checked"),
        "temperature not checked": raw["body_temperature_v1"].astype(str).str.lower().eq("not_checked"),
    })
    rows = {k: {"n": int(v.sum()), "high | not measured": (raw.loc[v, C.TARGET] == "high").mean(),
                "high | measured": (raw.loc[~v, C.TARGET] == "high").mean()} for k, v in art.items()}
    st.dataframe(pd.DataFrame(rows).T.style.format({"high | not measured": "{:.1%}", "high | measured": "{:.1%}"}), width="stretch")
    st.info("A missing result makes the rule unable to fire, so untested women look 'low risk'. Clinically an untested woman is unknown risk, not low risk.")
