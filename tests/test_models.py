"""Checks on the saved models. Skipped until training has been run once."""
import json

import joblib
import pytest

from student_performance import data
from student_performance.config import load_config
from student_performance.evaluate import clip_grades, score

CFG = load_config()
MODELS = CFG["paths"]["models_dir"]
pytestmark = pytest.mark.skipif(not MODELS.exists(), reason="run student_performance.train first")

# Targets written in the Assignment 1 proposal, section 10.4.
MAE_LIMITS = {"with_grades": 1.0, "early_warning": 2.41}


@pytest.mark.parametrize("name", MAE_LIMITS)
def test_saved_model_reproduces_its_metrics_and_meets_mae_target(name):
    model = joblib.load(MODELS / name / "model.joblib")
    metadata = json.loads((MODELS / name / "metadata.json").read_text(encoding="utf-8"))
    df = data.load_raw(CFG["paths"]["raw_data"])
    _, test_df = data.split(df, "G3", 10, 0.2, 42)
    result = score(test_df["G3"], clip_grades(model.predict(test_df[metadata["features"]])), 10)
    assert result == pytest.approx(metadata["test_metrics"], abs=1e-6)
    assert result["mae"] < MAE_LIMITS[name]
