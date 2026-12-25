import pandas as pd

from student_performance import data
from student_performance.config import load_config
from student_performance.demo_bad_data import make_bad_data
from student_performance.drift import check, simulate_shift
from student_performance.features import FEATURE_SETS

CFG = load_config()
RAW = data.load_raw(CFG["paths"]["raw_data"])
TRAIN, TEST = data.split(RAW, "G3", 10, 0.2, 42)
COLUMNS = FEATURE_SETS["with_grades"]


def test_cleaning_leaves_the_real_data_unchanged():
    cleaned, report = data.clean(RAW)
    assert sum(report.values()) == 0
    pd.testing.assert_frame_equal(cleaned, RAW, check_dtype=False)


def test_cleaning_removes_each_kind_of_bad_row(tmp_path):
    make_bad_data(RAW).to_csv(tmp_path / "bad.csv", sep=";", index=False)
    cleaned, report = data.clean(data.load_raw(tmp_path / "bad.csv"))
    assert report == {"missing_values": 2, "duplicates": 2, "out_of_range": 2, "unknown_category": 2}
    assert len(cleaned) == 14
    data.validate(cleaned)


def test_drift_check():
    assert check(TRAIN, TEST.head(20), COLUMNS, CFG["drift"])["status"] == "not_enough_data"
    assert check(TRAIN, TEST, COLUMNS, CFG["drift"])["status"] == "ok"
    shifted = check(TRAIN, simulate_shift(TEST, 1), COLUMNS, CFG["drift"])
    assert shifted["status"] == "retrain_suggested" and "absences" in shifted["drifted_features"]
