import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import DISCLAIMER, load_clean, load_final_model, page_setup, prep_settings, split
from maternal_risk import config as C
from maternal_risk.evaluation import metrics_at
from maternal_risk.modeling import build_pipeline

page_setup("3 - Models: training and inference", "🤖")
p = prep_settings()
X_train, X_test, y_train, y_test = split(p["include_actions"], p["include_outcomes"], p["drop_hb"], p["test_size"], p["seed"])
st.caption(f"Using the preprocessing from page 2: {p['strategy']} imputation, {X_train.shape[1]} features, "
           f"{len(X_train):,} training and {len(X_test):,} test women." + ("  **LEAKAGE ON**" if p["include_outcomes"] else ""))

tab_train, tab_predict = st.tabs(["Train a model", "Predict for a new patient"])

# =========================================================================================== training
with tab_train:
    name = st.selectbox("Algorithm", ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"], index=3)
    c1, c2, c3 = st.columns(3)
    hp = {}
    if name == "Logistic Regression":
        hp["C"] = c1.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0], value=1.0)
        hp["penalty"] = c2.radio("Penalty", ["l1", "l2"], horizontal=True)
        hp["balanced"] = c3.checkbox("class_weight = balanced", value=True)
    elif name == "Decision Tree":
        hp["max_depth"] = c1.slider("max_depth", 2, 14, 8)
        hp["min_samples_leaf"] = c2.slider("min_samples_leaf", 1, 100, 25)
        hp["balanced"] = c3.checkbox("class_weight = balanced", value=False)
    elif name == "Random Forest":
        hp["n_estimators"] = c1.slider("n_estimators", 50, 400, 300, 25)
        hp["max_depth"] = c2.slider("max_depth", 3, 25, 17)
        hp["min_samples_leaf"] = c3.slider("min_samples_leaf", 1, 20, 2)
        hp["max_features"] = c1.selectbox("max_features", ["sqrt", 0.3, 0.5], index=1)
    else:
        hp["n_estimators"] = c1.slider("n_estimators", 50, 500, 190, 10)
        hp["max_depth"] = c2.slider("max_depth", 2, 8, 6)
        hp["learning_rate"] = c3.select_slider("learning_rate", [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.03)
        hp["subsample"] = c1.slider("subsample", 0.5, 1.0, 0.65, 0.05)
        hp["colsample_bytree"] = c2.slider("colsample_bytree", 0.4, 1.0, 0.9, 0.05)

    def estimator():
        rs = p["seed"]
        if name == "Logistic Regression":
            return LogisticRegression(C=hp["C"], penalty=hp["penalty"], solver="liblinear", max_iter=3000,
                                      class_weight="balanced" if hp["balanced"] else None, random_state=rs)
        if name == "Decision Tree":
            return DecisionTreeClassifier(max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                          class_weight="balanced" if hp["balanced"] else None, random_state=rs)
        if name == "Random Forest":
            return RandomForestClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                          max_features=hp["max_features"], n_jobs=2, random_state=rs)
        return XGBClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], learning_rate=hp["learning_rate"],
                             subsample=hp["subsample"], colsample_bytree=hp["colsample_bytree"], eval_metric="logloss",
                             n_jobs=2, tree_method="hist", random_state=rs)

    if st.button("Train model", type="primary"):
        scale = name == "Logistic Regression" and p["scale_lr"]
        t0 = time.time()
        with st.spinner("Training ..."):
            pipe = build_pipeline(estimator(), X_train, scale, p["strategy"]).fit(X_train, y_train)
            prob = pipe.predict_proba(X_test)[:, 1]
        m = metrics_at(y_test, prob, 0.5)
        label = f"{name} #{len(st.session_state.get('runs', [])) + 1}"
        run = dict(label=label, name=name, hp=dict(hp), prep=dict(p), pipe=pipe, prob=prob, y_test=y_test.values,
                   features=list(X_train.columns), seconds=time.time() - t0, metrics=m)
        st.session_state.setdefault("runs", []).append(run)
        st.session_state["last_run"] = label

    runs = st.session_state.get("runs", [])
    if runs:
        st.subheader("Results on the held-out test set (threshold 0.5)")
        show = ["ROC_AUC", "PR_AUC", "recall_TPR", "specificity_TNR", "precision", "F1", "MCC", "Brier", "accuracy"]
        tbl = pd.DataFrame({r["label"]: {**{k: r["metrics"][k] for k in show}, "train seconds": r["seconds"],
                                         "leakage on": r["prep"]["include_outcomes"]} for r in runs}).T
        st.dataframe(tbl.style.format({c: "{:.3f}" for c in show + ["train seconds"]}), width="stretch")
        last = runs[-1]["metrics"]
        a, b, c, d = st.columns(4)
        a.metric("True positives", int(last["TP"])); b.metric("False negatives (missed high risk)", int(last["FN"]))
        c.metric("False positives", int(last["FP"])); d.metric("True negatives", int(last["TN"]))
        st.caption("Compare runs here; the full dashboard (ROC/PR, threshold trade-off) is on page 4. Run list resets when the browser session ends.")
        if st.button("Clear runs"):
            st.session_state["runs"] = []
            st.rerun()
    else:
        st.info("Choose an algorithm and hyper-parameters, then press **Train model**. Defaults are the values found by the notebook's randomised search.")

# =========================================================================================== inference
with tab_predict:
    st.markdown("Enter first-visit information. Everything not entered is set to the typical (median / most frequent) value of the training data.")
    source_opts = ["Saved final model (XGBoost, tuned in the notebook)"]
    runs = st.session_state.get("runs", [])
    source_opts += [r["label"] for r in runs]
    source = st.selectbox("Model", source_opts, index=len(source_opts) - 1 if runs else 0)
    if source.startswith("Saved"):
        art = load_final_model()
        pipe, feats, threshold, leak = art["pipeline"], art["features"], art["threshold_recall95"], False
        X_ref, _, _ = load_clean(False, False)
    else:
        run = next(r for r in runs if r["label"] == source)
        pipe, feats, threshold, leak = run["pipe"], run["features"], 0.5, run["prep"]["include_outcomes"]
        X_ref, _, _ = load_clean(run["prep"]["include_actions"], run["prep"]["include_outcomes"])
    if leak:
        st.error("This model was trained with post-delivery outcomes, which cannot be entered here; predictions are not meaningful.")

    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", 11, 50, 27)
        gravida = c1.number_input("Number of pregnancies (including this one)", 1, 16, 3)
        parity = c1.number_input("Previous deliveries", 0, 15, 2)
        weeks = c2.number_input("Gestational age (weeks)", 1, 42, 20)
        height = c2.number_input("Height (cm)", 120.0, 190.0, 156.0)
        weight = c2.number_input("Weight (kg)", 30.0, 130.0, 59.0)
        hb_measured = c3.checkbox("Haemoglobin measured", value=True)
        hb = c3.number_input("Haemoglobin (g/dL)", 3.0, 20.0, 12.5, 0.1, disabled=False)
        bp_measured = c3.checkbox("Blood pressure measured", value=True)
        sys_bp = c3.number_input("Systolic BP", 70, 220, 115)
        dia_bp = c3.number_input("Diastolic BP", 40, 140, 70)
        st.markdown("**History and conditions**")
        h1, h2, h3, h4 = st.columns(4)
        prior_cs = h1.checkbox("Previous caesarean"); hiv = h1.checkbox("HIV"); diabetes = h1.checkbox("Diabetes")
        heart = h2.checkbox("Heart problems"); hyp = h2.checkbox("Chronic hypertension"); sickle = h2.checkbox("Sickle cell / blood disorder")
        asthma = h3.checkbox("Asthma"); smoking = h3.checkbox("Smoking"); alcohol = h3.checkbox("Alcohol / drug use")
        ipv = h4.checkbox("Intimate-partner violence"); twin = h4.checkbox("Twin pregnancy (scan)"); misc = h4.checkbox("Previous miscarriage")
        bleed = h2.checkbox("Bleeding in previous pregnancy")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = {}
        for c in feats:
            s = X_ref[c] if c in X_ref else None
            if s is None:
                row[c] = np.nan
            elif pd.api.types.is_numeric_dtype(s):
                row[c] = s.median()
            else:
                row[c] = s.mode(dropna=True).iloc[0] if s.notna().any() else "missing"
        bmi = weight / (height / 100) ** 2
        chronic = [heart, hyp, diabetes, sickle, asthma, hiv]
        prev = [prior_cs, misc, bleed]
        set_ = {
            "age": age, "no_pregnancy": gravida, "number_of_prior_deliveries": parity,
            "duration_of_pregnancy_weeks_": weeks, "pregnant_week_number_v1": weeks, "height_cm": height, "weight_kg": weight, "bmi": bmi,
            "adolescent_mother": float(age < 18), "advanced_maternal_age": float(age >= 35), "grand_multipara": float(gravida >= 5),
            "short_stature": float(height < 150), "underweight": float(bmi < 18.5), "obese": float(bmi >= 30),
            "prior_caesarean_delivery": float(prior_cs), "hiv": float(hiv), "diabetes_mellitus": float(diabetes), "heart_problems": float(heart),
            "hypertension": float(hyp), "sickle_cell_or_haematological_disorders": float(sickle), "asthma": float(asthma),
            "smoking": float(smoking), "smoking_v1": float(smoking), "alcohol_and_drugs_abuse_v1": float(alcohol),
            "intimate_partner_violence_v1": float(ipv), "twin_pregnancy": float(twin), "miscarriages_or_abortions": float(misc),
            "bleeding_in_previous_pregnancies": float(bleed),
            "n_chronic_conditions": float(sum(chronic)), "n_prev_obstetric_complications": float(sum(prev)),
            "n_psychosocial_risks": float(smoking + alcohol + ipv),
            "hemoglobin_check_result_v1": hb if hb_measured else np.nan, "hb_missing": float(not hb_measured),
            "anaemia_who": float(hb < 11) if hb_measured else np.nan, "hemoglobin_check_v1": float(hb_measured),
            "systolic_bp": sys_bp if bp_measured else np.nan, "diastolic_bp": dia_bp if bp_measured else np.nan,
            "pulse_pressure": (sys_bp - dia_bp) if bp_measured else np.nan,
            "mean_arterial_pressure": (dia_bp + (sys_bp - dia_bp) / 3) if bp_measured else np.nan,
            "bp_hypertensive": float(sys_bp >= 140 or dia_bp >= 90) if bp_measured else np.nan,
        }
        row.update({k: v for k, v in set_.items() if k in row})
        prob = float(pipe.predict_proba(pd.DataFrame([row])[feats])[:, 1][0])
        r1, r2 = st.columns(2)
        r1.metric("Predicted probability of HIGH risk", f"{prob:.1%}")
        flag = prob >= threshold
        (r2.error if flag else r2.success)(
            f"{'HIGH risk - refer / review' if flag else 'Low risk by this model'}  (threshold {threshold:.2f})")
        st.progress(min(max(prob, 0.0), 1.0))
        if not hb_measured:
            st.warning("No haemoglobin result: in the training data such women are mostly labelled low risk because the labelling rule cannot fire "
                       "without a value. That does **not** mean they are safe - measure haemoglobin and re-run.")
        st.caption(f"The saved model uses the recall-oriented threshold {threshold:.2f} (95 % of high-risk women caught in cross-validation); "
                   "trained-in-session models use 0.5." if source.startswith("Saved") else "Models trained in this session use threshold 0.5.")
        st.info(DISCLAIMER)