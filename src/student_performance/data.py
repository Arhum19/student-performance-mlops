"""Stages 1-3: read the raw file, check it, and make the locked test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from .features import ALL_COLUMNS, CATEGORIES, NUMERIC_RANGES


def load_raw(path) -> pd.DataFrame:
    # The file uses ";" between values, and G1/G2 are quoted, so convert them.
    df = pd.read_csv(path, sep=";")
    for column in df.columns.intersection(list(NUMERIC_RANGES)):
        df[column] = pd.to_numeric(df[column], errors="coerce")  # text such as "abc" becomes missing
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove unusable rows and report how many were removed for each reason.

    Rows are dropped rather than filled in, because guessing a student's details
    would add made-up information. The original file is never changed.
    """
    df = df.copy()
    for column in df.columns.intersection(list(CATEGORIES)):
        df[column] = df[column].str.strip()
    report = {}

    def drop(reason, bad):
        nonlocal df
        report[reason] = int(bad.sum())
        df = df[~bad]

    drop("missing_values", df.isna().any(axis=1))
    drop("duplicates", df.duplicated())
    out_of_range = pd.Series(False, index=df.index)
    for column, (low, high) in NUMERIC_RANGES.items():
        out_of_range |= ~df[column].between(low, high)
    drop("out_of_range", out_of_range)
    unknown = pd.Series(False, index=df.index)
    for column, allowed in CATEGORIES.items():
        unknown |= ~df[column].isin(allowed)
    drop("unknown_category", unknown)
    for column in NUMERIC_RANGES:
        df[column] = df[column].astype(int)
    return df.reset_index(drop=True), report


def validate(df: pd.DataFrame, rows: int | None = None, columns: int | None = None) -> None:
    """Raise ValueError listing every problem found, instead of training on bad data."""
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    problems = []
    if rows is not None and len(df) != rows:
        problems.append(f"expected {rows} rows, found {len(df)}")
    if columns is not None and df.shape[1] != columns:
        problems.append(f"expected {columns} columns, found {df.shape[1]}")
    if df.isna().any().any():
        problems.append(f"{int(df.isna().sum().sum())} missing values")
    if df.duplicated().any():
        problems.append(f"{int(df.duplicated().sum())} duplicate rows")
    for column, (low, high) in NUMERIC_RANGES.items():
        if not df[column].dropna().between(low, high).all():
            problems.append(f"{column} has values outside {low}-{high}")
    for column, allowed in CATEGORIES.items():
        unknown = set(df[column].dropna()) - set(allowed)
        if unknown:
            problems.append(f"{column} has unknown values {sorted(map(str, unknown))}")
    if problems:
        raise ValueError("Data checks failed: " + "; ".join(problems))


def split(df: pd.DataFrame, target: str, pass_mark: float, test_size: float, seed: int):
    """80/20 split that keeps the same share of at-risk students in both parts."""
    return train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df[target] < pass_mark
    )
