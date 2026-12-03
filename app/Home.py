import streamlit as st

from common import DISCLAIMER, load_raw, page_setup, load_report
from maternal_risk import config as C

page_setup("Maternal Health Risk Stratification", "🤰")
st.caption("MHRS Tanzania dataset (Mwifunyi et al., 2025, CC BY 4.0) - coursework 6COSC017C-n, Machine Learning and Data Analytics")

raw = load_raw()
high = (raw[C.TARGET] == "high").mean()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Women", f"{len(raw):,}")
c2.metric("Columns (raw)", raw.shape[1])
c3.metric("High-risk share", f"{high:.1%}")
try:
    cv = load_report("cv_results.csv", index_col=0)
    c4.metric("Best CV ROC-AUC", f"{cv['CV ROC-AUC (mean)'].max():.3f}")
except Exception:
    c4.metric("Best CV ROC-AUC", "-")

st.markdown("""
### Question
Can a woman's risk class (**high / low**) be predicted at her **first antenatal visit**, using only information
a health worker already has at that moment?

### What this app lets you do
| Page | Purpose |
|---|---|
| **1 Data Exploration** | Distributions, missing values, correlations and the haemoglobin rule behind the label |
| **2 Preprocessing** | Choose imputation, scaling and which feature groups are allowed (leakage on/off) |
| **3 Models** | Train a model with your own hyper-parameters and predict for a new patient |
| **4 Evaluation** | Dashboard: metrics, ROC/PR, threshold trade-off, leakage ablation, bias audit |

### Three things to know before reading any score
1. **`Risk` behaves like a rule.** Every woman with haemoglobin below 12 g/dL is labelled high, and part of the labels is set by
   post-delivery outcomes. High accuracy therefore partly measures how well the rule is recovered.
2. **Leakage is excluded by default.** Outcomes of the delivery, later visits and clinician actions are not used as inputs.
   Page 2 lets you switch them on to see how much they would inflate the results.
3. **No test is not the same as low risk.** Women without a haemoglobin result are mostly labelled low, so the model
   under-protects them. See the bias audit on page 4.
""")
st.warning(DISCLAIMER)
st.caption("Use the sidebar to move between pages.")
