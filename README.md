# Maternal Health Risk Stratification (Tanzania)

Machine-learning analysis of the *MHRS Tanzania* dataset (Mwifunyi et al., 2025; CC BY 4.0) for the module
**6COSC017C-n Machine Learning and Data Analytics, CW1**.

**Question:** can a woman's risk class (`high` / `low`) be predicted at her **first antenatal visit**, using only information
available at that moment?

## Key points
* All 7,982 women are kept - cleaning removes **columns**, never rows.
* The `Risk` label behaves like a rule (e.g. haemoglobin < 12 g/dL always means `high`) and is partly defined by **post-delivery outcomes**.
  These outcome columns, later visits and postnatal blocks are excluded as **target leakage**; the effect is quantified in an ablation study.
* Four models are tuned with 5-fold CV and compared on a held-out test set: Logistic Regression, Decision Tree, Random Forest, XGBoost.
* Clinical metrics are used (recall of the high class, specificity, ROC-AUC, PR-AUC, Brier), plus a subgroup bias audit.

## Repository layout
```
.
├── data/
│   ├── raw/maternal_data_FINAL_CLEANED_v5.csv   # original file, never modified
│   └── README.md                                 # source, licence, citation
├── notebooks/01_maternal_risk_analysis.ipynb     # full workflow: EDA -> cleaning -> models -> evaluation
├── src/maternal_risk/
│   ├── config.py          # paths, target, leakage column groups
│   ├── preprocessing.py   # cleaning, feature engineering, sklearn preprocessor
│   ├── modeling.py        # models, search spaces, tuning
│   └── evaluation.py      # metrics, recall-oriented threshold, subgroup audit
├── app/                   # multi-page Streamlit app
│   ├── Home.py
│   ├── common.py          # cached loaders shared by all pages
│   ├── requirements.txt   # lean list used for deployment
│   └── pages/             # 1 Data Exploration, 2 Preprocessing, 3 Models, 4 Evaluation
├── .streamlit/config.toml
├── tests/                 # pytest: cleaning pipeline + app smoke tests
├── reports/               # exported tables and figures
├── models/                # exported final model (joblib)
├── docs/                  # commit plan, references
├── requirements.txt       # pinned dependencies
├── Dockerfile             # container build (notebook + app)
└── LICENSE                # MIT
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the notebook
```bash
jupyter lab notebooks/01_maternal_risk_analysis.ipynb
# or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/01_maternal_risk_analysis.ipynb
```
Runtime is roughly 4-5 minutes on 2 CPU cores. Random seed: `42`.

## Run the Streamlit app
```bash
streamlit run app/Home.py
```
Pages: **1 Data Exploration** (filters, missing values, distributions, correlation, label audit), **2 Preprocessing** (imputation, scaling, leakage switches,
cleaning log), **3 Models** (train with your own hyper-parameters; predict for a new patient), **4 Evaluation** (live threshold trade-off, model comparison,
leakage ablation, subgroup bias audit).

**Deployment (Streamlit Community Cloud):** push the repository to GitHub, then *New app* -> repository, branch `main`, main file path `app/Home.py`.
The app reads `data/raw/*.csv`, `models/final_model.joblib` and `reports/` from the repository, so these must be committed.
Live app: https://maternal-risk-jjxe65bbksy93hhkeu2ecx.streamlit.app/ 

## Tests
```bash
pytest -q
```

## Docker
```bash
docker build -t maternal-risk .
docker run -p 8501:8501 maternal-risk
```

## Data and ethics
The dataset is published by its authors under CC BY 4.0 (see `data/README.md`). It contains no direct identifiers,
but it is health data: results are for coursework only and the model is **not** a clinical decision tool.

## Reference
Mwifunyi, R. et al. (2025) *Dataset for Maternal Health Risks Stratification (MHRS) in Tanzania*. Zenodo. [doi:10.5281/zenodo.19116572.](https://zenodo.org/records/19116572)
