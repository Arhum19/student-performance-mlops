"""Stage 11: has the data coming into the app moved away from the training data?

Run with:  python -m student_performance.drift          (checks the prediction log)
           python -m student_performance.drift --demo   (SIMULATED data, for showing it works)

It only advises. Retraining is always started by a person.
"""
import argparse
import json

import numpy as np
import pandas as pd

from . import data
from .config import ROOT, load_config
from .features import CATEGORIES, FEATURE_SETS


def psi(reference: pd.Series, current: pd.Series, categorical: bool) -> float:
    """Population Stability Index: 0 = same spread of values, above 0.25 = large change."""
    if categorical:
        groups = sorted(set(reference) | set(current))
        ref, cur = (s.value_counts().reindex(groups, fill_value=0).to_numpy() for s in (reference, current))
    else:
        edges = np.unique(np.quantile(reference, [0.2, 0.4, 0.6, 0.8]))
        bins = np.concatenate([[-np.inf], edges, [np.inf]])
        ref, cur = (np.histogram(s, bins)[0] for s in (reference, current))
    # Add half a record to each group so an empty group does not divide by zero.
    ref, cur = ((c + 0.5) / (c + 0.5).sum() for c in (ref, cur))
    return float(((cur - ref) * np.log(cur / ref)).sum())


def check(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], cfg: dict) -> dict:
    if len(current) < cfg["min_records"]:
        return {"status": "not_enough_data", "records": len(current), "needed": cfg["min_records"]}
    scores = {c: round(psi(reference[c], current[c], c in CATEGORIES), 3) for c in columns}
    drifted = {c: s for c, s in sorted(scores.items(), key=lambda x: -x[1]) if s > cfg["psi_threshold"]}
    return {
        "status": "retrain_suggested" if len(drifted) >= cfg["min_drifted_features"] else "ok",
        "records": len(current),
        "drifted_features": drifted,
        "highest_psi": max(scores.values()),
    }


def read_log(path, feature_set: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame([r["inputs"] for r in records if r["feature_set"] == feature_set])


def simulate_shift(students: pd.DataFrame, seed: int) -> pd.DataFrame:
    """SIMULATED students: more absences, less study time, lower grades, older."""
    rng = np.random.default_rng(seed)
    shifted = students.copy()
    shifted["absences"] = (shifted["absences"] + rng.integers(8, 20, len(shifted))).clip(0, 93)
    shifted["studytime"] = 1
    shifted["age"] = (shifted["age"] + 2).clip(15, 22)
    for column in ("G1", "G2"):
        shifted[column] = (shifted[column] - 4).clip(0, 20)
    return shifted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demo", action="store_true", help="use held-out and simulated students instead of the log")
    args = parser.parse_args()
    cfg = load_config()
    d, seed = cfg["data"], cfg["training"]["random_seed"]
    df, _ = data.clean(data.load_raw(cfg["paths"]["raw_data"]))
    train_df, test_df = data.split(df, d["target"], d["pass_mark"], cfg["training"]["test_size"], seed)

    if args.demo:
        columns = FEATURE_SETS["with_grades"]
        report = {
            "note": "DEMO. Group 1 is real held-out students. Group 2 is SIMULATED data.",
            "real_held_out_students": check(train_df, test_df, columns, cfg["drift"]),
            "simulated_different_students": check(train_df, simulate_shift(test_df, seed), columns, cfg["drift"]),
        }
        name = "drift_demo.json"
    else:
        log_path = ROOT / cfg["logging"]["folder"] / cfg["logging"]["prediction_log"]
        report = {n: check(train_df, read_log(log_path, n), c, cfg["drift"]) for n, c in FEATURE_SETS.items()}
        name = "drift_report.json"
    text = json.dumps(report, indent=2)
    (cfg["paths"]["reports_dir"] / name).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
