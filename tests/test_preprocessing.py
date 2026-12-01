"""Basic sanity tests for the cleaning pipeline (run with: pytest)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maternal_risk import config as C                                   # noqa: E402
from maternal_risk.preprocessing import clean_first_visit, select_columns  # noqa: E402


def _raw():
    return pd.read_csv(C.RAW_DATA, low_memory=False)


def test_no_rows_dropped():
    raw = _raw()
    X, y, _ = clean_first_visit(raw)
    assert len(X) == len(raw) == len(y)


def test_no_leakage_columns_in_features():
    raw = _raw()
    X, _, _ = clean_first_visit(raw)
    forbidden = set(C.OUTCOME_COLS) | set(C.ACTION_COLS) | {C.TARGET, C.ID_COL}
    assert not forbidden & set(X.columns)
    assert not any(C.is_later_visit_col(c) for c in X.columns)


def test_impossible_haemoglobin_removed():
    X, _, _ = clean_first_visit(_raw())
    hb = X["hemoglobin_check_result_v1"].dropna()
    assert hb.between(*C.PLAUSIBLE["hb"]).all()


def test_blood_pressure_parsed_to_numbers():
    X, _, _ = clean_first_visit(_raw())
    assert "blood_pressure_v1" not in X
    assert X["systolic_bp"].dropna().between(*C.PLAUSIBLE["sys_bp"]).all()


def test_target_is_binary():
    _, y, _ = clean_first_visit(_raw())
    assert set(np.unique(y)) == {0, 1}
