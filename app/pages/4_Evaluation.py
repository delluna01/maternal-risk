import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score, roc_curve

from common import ROOT, load_final_model, load_report, page_setup, split
from maternal_risk.evaluation import metrics_at

page_setup("4 - Evaluation dashboard", "📈")
st.markdown("""
**Clinical metric choice.** A missed high-risk woman (false negative) is worse than an extra referral (false positive), so recall of the
high class and specificity are reported next to the threshold-independent ROC-AUC and PR-AUC (more informative with imbalance), F1, MCC and the Brier score.
""")

tab_live, tab_cmp, tab_abl, tab_bias, tab_runs = st.tabs(
    ["Saved final model (live threshold)", "Model comparison", "Leakage ablation", "Bias audit", "My experiments"])


@st.cache_data(show_spinner="Scoring test set ...")
def final_test_scores():
    art = load_final_model()
    _, X_test, _, y_test = split(False, False, False, 0.20, 42)
    return y_test.values, art["pipeline"].predict_proba(X_test[art["features"]])[:, 1]


# ======================================================================================= live
with tab_live:
    art = load_final_model()
    y_true, prob = final_test_scores()
    st.write(f"Model: **{art['name']}** - evaluated on the held-out 20 % test set ({len(y_true):,} women, never used for tuning or selection).")
    default_thr = float(art["threshold_recall95"])
    mode = st.radio("Operating point", ["Recall >= 95 % threshold (chosen on training data)", "Default 0.5", "Custom"], horizontal=True)
    thr = default_thr if mode.startswith("Recall") else 0.5 if mode == "Default 0.5" else st.slider("Threshold", 0.01, 0.99, default_thr, 0.01)
    m = metrics_at(y_true, prob, thr)
    k = st.columns(6)
    k[0].metric("Threshold", f"{thr:.2f}")
    k[1].metric("Recall (high)", f"{m['recall_TPR']:.1%}")
    k[2].metric("Specificity", f"{m['specificity_TNR']:.1%}")
    k[3].metric("Precision", f"{m['precision']:.1%}")
    k[4].metric("ROC-AUC", f"{m['ROC_AUC']:.3f}")
    k[5].metric("PR-AUC", f"{m['PR_AUC']:.3f}")
    c1, c2, c3 = st.columns(3)
    with c1:
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ConfusionMatrixDisplay.from_predictions(y_true, (prob >= thr).astype(int), display_labels=["low", "high"], ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Confusion matrix")
        st.pyplot(fig)
        st.caption(f"Missed high-risk women: {int(m['FN'])}; unnecessary referrals: {int(m['FP'])}.")
    with c2:
        fpr, tpr, _ = roc_curve(y_true, prob)
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.plot(fpr, tpr); ax.plot([0, 1], [0, 1], "k:")
        ax.scatter([1 - m["specificity_TNR"]], [m["recall_TPR"]], c="#c8553d", zorder=3, label="selected threshold")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve"); ax.legend(fontsize=8)
        st.pyplot(fig)
    with c3:
        pr, rc, _ = precision_recall_curve(y_true, prob)
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.plot(rc, pr); ax.scatter([m["recall_TPR"]], [m["precision"]], c="#c8553d", zorder=3)
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
        st.pyplot(fig)
    ts = np.linspace(0.02, 0.98, 49)
    curve = pd.DataFrame([{"threshold": t, **{k_: metrics_at(y_true, prob, t)[k_] for k_ in ["recall_TPR", "specificity_TNR"]}} for t in ts]).set_index("threshold")
    st.line_chart(curve)
    st.caption("Lowering the threshold catches more high-risk women but refers more women who are not high risk. Which point is right is a clinical decision.")

    st.subheader("Permutation importance (notebook)")
    img = ROOT / "reports" / "figures" / "08_importance.png"
    if img.exists():
        st.image(str(img), width=520)

# ======================================================================================= comparison
with tab_cmp:
    try:
        res = load_report("test_metrics.csv", index_col=[0, 1])
        res.index.names = ["model", "operating point"]
        cv = load_report("cv_results.csv", index_col=0)
        st.subheader("Cross-validation (5-fold, training set)")
        st.dataframe(cv.dropna(axis=1, how="all"), width="stretch")
        st.subheader("Held-out test set")
        point = st.radio("Operating point", ["threshold 0.5", "recall>=95% threshold"], horizontal=True)
        sub = res.xs(point, level="operating point") if point in res.index.get_level_values(1) else res.xs("threshold 0.5", level="operating point")
        show = ["ROC_AUC", "PR_AUC", "recall_TPR", "specificity_TNR", "precision", "F1", "MCC", "Brier", "accuracy"]
        st.dataframe(sub[show].style.format("{:.3f}").highlight_max(axis=0, subset=[c for c in show if c != "Brier"], color="#d9f0e3"), width="stretch")
        ci = load_report("auc_bootstrap_ci.csv", index_col=0)
        st.subheader("ROC-AUC with 95 % bootstrap interval")
        st.dataframe(ci.style.format("{:.3f}"), width="stretch")
        st.caption("Intervals of the tree ensembles overlap: the difference between Random Forest and XGBoost is not significant. "
                   "The single rule 'Hb < 12 g/dL' is a strong baseline - machine learning adds recall by recovering the history-based criteria of the label.")
        img = ROOT / "reports" / "figures" / "05_roc_pr_calibration.png"
        if img.exists():
            st.image(str(img), width="stretch")
    except FileNotFoundError:
        st.warning("Run the notebook first to create the report tables in `reports/`.")

# ======================================================================================= ablation
with tab_abl:
    try:
        ab = load_report("ablation.csv")
        st.markdown("""
Same split and models, different feature sets:
**S1** main (valid) | **S2** no haemoglobin | **S3** + clinician actions | **S0** + delivery outcomes (**invalid**, leakage).
""")
        pivot = ab.pivot(index="scenario", columns="model", values="ROC_AUC")
        st.bar_chart(pivot)
        st.dataframe(ab.style.format({c: "{:.3f}" for c in ["ROC_AUC", "PR_AUC", "recall_TPR", "specificity_TNR", "accuracy"]}), width="stretch", hide_index=True)
        st.info("Without haemoglobin the ROC-AUC falls to about 0.78, so performance rests on one measurement. Delivery outcomes push scores up "
                "because they directly define part of the label - information that does not exist at the first visit.")
    except FileNotFoundError:
        st.warning("Run the notebook first to create `reports/ablation.csv`.")

# ======================================================================================= bias
with tab_bias:
    try:
        au = load_report("subgroup_audit.csv")
        st.markdown("Recall (TPR), false-positive rate and AUC of the final model at its recall-oriented threshold, per subgroup of the **test set**. "
                    "District, ethnicity and income are not in the data, so fairness across them cannot be assessed.")
        grouping = st.selectbox("Grouping", au["grouping"].unique())
        sub = au[au.grouping == grouping].set_index("group")
        st.dataframe(sub.drop(columns="grouping").style.format({"share_high_risk": "{:.1%}", "recall_TPR": "{:.1%}", "false_positive_rate": "{:.1%}", "ROC_AUC": "{:.3f}"}), width="stretch")
        st.bar_chart(sub[["recall_TPR", "false_positive_rate"]])
        if grouping == "haemoglobin result":
            st.warning("Women without a haemoglobin result have markedly more false positives and lower recall and AUC: the model is least reliable "
                       "where information is scarcest.")
    except FileNotFoundError:
        st.warning("Run the notebook first to create `reports/subgroup_audit.csv`.")

# ======================================================================================= my runs
with tab_runs:
    runs = st.session_state.get("runs", [])
    if not runs:
        st.info("Train models on the **Models** page; they will appear here for comparison.")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for r in runs:
            fpr, tpr, _ = roc_curve(r["y_test"], r["prob"]); axes[0].plot(fpr, tpr, label=f"{r['label']} ({roc_auc_score(r['y_test'], r['prob']):.3f})")
            pr, rc, _ = precision_recall_curve(r["y_test"], r["prob"]); axes[1].plot(rc, pr, label=r["label"])
        axes[0].plot([0, 1], [0, 1], "k:"); axes[0].set(title="ROC (your runs)", xlabel="FPR", ylabel="TPR"); axes[0].legend(fontsize=7)
        axes[1].set(title="Precision-recall (your runs)", xlabel="Recall", ylabel="Precision")
        st.pyplot(fig)
        sel = st.selectbox("Run", [r["label"] for r in runs], index=len(runs) - 1)
        r = next(x for x in runs if x["label"] == sel)
        thr = st.slider("Threshold for this run", 0.01, 0.99, 0.5, 0.01)
        m = metrics_at(r["y_test"], r["prob"], thr)
        a = st.columns(4)
        a[0].metric("Recall", f"{m['recall_TPR']:.1%}"); a[1].metric("Specificity", f"{m['specificity_TNR']:.1%}")
        a[2].metric("Missed high risk", int(m["FN"])); a[3].metric("Unnecessary referrals", int(m["FP"]))
        st.json({"hyper-parameters": r["hp"], "preprocessing": {k: v for k, v in r["prep"].items()}}, expanded=False)
