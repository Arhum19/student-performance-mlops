import numpy as np
import pandas as pd
import pytest

from student_performance import data
from student_performance.config import load_config
from student_performance.evaluate import clip_grades, score
from student_performance.features import FEATURE_SETS, build_preprocessor

CFG = load_config()


@pytest.fixture
def df():
    return data.load_raw(CFG["paths"]["raw_data"])


def test_real_data_passes_checks(df):
    data.validate(df, 649, 33)


@pytest.mark.parametrize(
    "column, value, message",
    [("G1", 25, "G1"), ("school", "XX", "school"), ("age", np.nan, "missing values")],
)
def test_bad_values_are_rejected(df, column, value, message):
    df[column] = df[column].astype(object)
    df.loc[0, column] = value
    if column != "school":
        df[column] = pd.to_numeric(df[column])
    with pytest.raises(ValueError, match=message):
        data.validate(df)


def test_missing_column_and_duplicates_are_rejected(df):
    with pytest.raises(ValueError, match="Missing columns"):
        data.validate(df.drop(columns="G2"))
    with pytest.raises(ValueError, match="duplicate"):
        data.validate(pd.concat([df, df.head(1)]))


def test_split_is_disjoint_stratified_and_repeatable(df):
    train, test = data.split(df, "G3", 10, 0.2, 42)
    again, _ = data.split(df, "G3", 10, 0.2, 42)
    assert len(train) + len(test) == 649 and not set(train.index) & set(test.index)
    assert abs((train.G3 < 10).mean() - (test.G3 < 10).mean()) < 0.01
    assert train.index.equals(again.index)


def test_target_never_used_as_a_feature():
    assert all("G3" not in columns for columns in FEATURE_SETS.values())
    assert not {"G1", "G2"} & set(FEATURE_SETS["early_warning"])


def test_unknown_category_does_not_crash_preprocessing(df):
    columns = FEATURE_SETS["with_grades"]
    pre = build_preprocessor(columns).fit(df[columns])
    row = df[columns].head(1).assign(Mjob="astronaut")
    with pytest.warns(UserWarning, match="unknown categories"):
        assert np.isfinite(pre.transform(row)).all()


def test_metrics_and_clipping():
    assert clip_grades([-3, 12, 25]).tolist() == [0, 12, 20]
    result = score([5, 8, 12, 15], [6, 11, 12, 9], pass_mark=10)
    assert result["mae"] == pytest.approx(2.5)
    assert result["risk_recall"] == 0.5 and result["risk_precision"] == 0.5
