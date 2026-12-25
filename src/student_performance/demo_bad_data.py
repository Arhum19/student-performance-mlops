"""Shows the data checks catching bad data. The bad rows are SIMULATED and never trained on.

Run with:  python -m student_performance.demo_bad_data
"""
import json

import pandas as pd

from . import data
from .config import load_config


def make_bad_data(df: pd.DataFrame) -> pd.DataFrame:
    """Take 20 real rows and damage 6 of them on purpose, then repeat 2 good ones."""
    bad = df.head(20).astype(object).reset_index(drop=True)
    bad.loc[0, "G1"] = None
    bad.loc[1, "age"] = "abc"
    bad.loc[2, "G2"] = 25
    bad.loc[3, "absences"] = -5
    bad.loc[4, "school"] = "XYZ"
    bad.loc[5, "Mjob"] = "astronaut"
    return pd.concat([bad, bad.iloc[[10, 11]]], ignore_index=True)


def main() -> None:
    cfg = load_config()
    folder = cfg["paths"]["reports_dir"] / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SIMULATED_bad_data.csv"
    make_bad_data(data.load_raw(cfg["paths"]["raw_data"])).to_csv(path, sep=";", index=False)

    df = data.load_raw(path)
    print(f"Simulated file: {len(df)} rows, 8 of them bad on purpose\n")
    try:
        data.validate(df)
        print("Checks passed (this should not happen)")
    except ValueError as error:
        print(f"1. Checks refuse the file:\n   {error}\n")
    cleaned, report = data.clean(df)
    data.validate(cleaned)
    print(f"2. Cleaning removed: {json.dumps(report)}\n")
    print(f"3. {len(cleaned)} good rows remain and pass every check")


if __name__ == "__main__":
    main()
