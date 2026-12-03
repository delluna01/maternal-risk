# Harvard reference list (draft)

Only cite what the report really uses. Check each entry against the original source before submitting.

**Dataset and domain**
- Mwifunyi, R. et al. (2025) *Dataset for Maternal Health Risks Stratification (MHRS) in Tanzania*. Version 1. Zenodo. doi:10.5281/zenodo.19116572.
- World Health Organization (2011) *Haemoglobin concentrations for the diagnosis of anaemia and assessment of severity*. Geneva: WHO (WHO/NMH/NHD/MNM/11.1).

**Methods**
- Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5-32.
- Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system', in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. New York: ACM, pp. 785-794.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825-2830.

**Leakage, missing data, evaluation, fairness**
- Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data mining: formulation, detection, and avoidance', *ACM Transactions on Knowledge Discovery from Data*, 6(4), article 15.
- Little, R.J.A. and Rubin, D.B. (2019) *Statistical analysis with missing data*. 3rd edn. Hoboken, NJ: Wiley.
- Saito, T. and Rehmsmeier, M. (2015) 'The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets', *PLOS ONE*, 10(3), e0118432.
- Obermeyer, Z., Powers, B., Vogeli, C. and Mullainathan, S. (2019) 'Dissecting racial bias in an algorithm used to manage the health of populations', *Science*, 366(6464), pp. 447-453.

## Where each is used
| Source | Section |
|---|---|
| Mwifunyi et al. (2025) | Introduction, dataset origin and licence |
| WHO (2011) | EDA / label audit (Hb cut-offs 11 vs 12 g/dL) |
| Kaufman et al. (2012) | Leakage discussion |
| Little and Rubin (2019) | Imputation choice |
| Breiman (2001), Chen and Guestrin (2016), Pedregosa et al. (2011) | Algorithms and implementation |
| Saito and Rehmsmeier (2015) | Why PR-AUC with imbalance |
| Obermeyer et al. (2019) | Subgroup audit and ethics |
