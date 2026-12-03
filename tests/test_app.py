"""Smoke tests: every Streamlit page must render without raising (run with: pytest)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
PAGES = ["Home.py", "pages/1_Data_Exploration.py", "pages/2_Preprocessing.py", "pages/3_Models.py", "pages/4_Evaluation.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(APP / page), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]


def test_prediction_low_haemoglobin_is_high_risk():
    at = AppTest.from_file(str(APP / "pages/3_Models.py"), default_timeout=300).run()
    for ni in at.number_input:
        if ni.label == "Haemoglobin (g/dL)":
            ni.set_value(9.0)
    [b for b in at.button if b.label == "Predict"][0].click().run(timeout=120)
    prob = [m.value for m in at.metric if m.label.startswith("Predicted")][0]
    assert float(prob.strip("%")) > 90
