# Dataset

**Dataset for Maternal Health Risks Stratification (MHRS) in Tanzania**

| | |
|---|---|
| Authors | Rukia Mwifunyi, Nyaura Kibinda, Theresia Masoi, Noe Elisa, Florence Upendo Rashidi, Kilavo Hassan, Mustafa Mohsini, Lilian Mnabwiru, Yahaya Hussein, Saturini Manangwa |
| Publisher | Zenodo (University of Dodoma / Muhimbili National Hospital; sponsored by LACUNA) |
| Published | 30 April 2025, version 1 (collection 20 May 2024 - 30 March 2025) |
| DOI / URL | 10.5281/zenodo.19116572 - https://zenodo.org/records/19116572 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| File used | `raw/maternal_data_FINAL_CLEANED_v5.csv` (7,982 rows x 681 columns) |

Pregnant women from five Tanzanian districts (Chamwino, Mkuranga, Meatu, Mbulu, Kilolo). The target column `Risk` is `high` / `low`.
The record does not document how `Risk` was assigned; see the notebook (Section 3) for an empirical audit of the label.

The file is kept unmodified in `raw/`. All cleaning is done in code (`src/maternal_risk/preprocessing.py`).
