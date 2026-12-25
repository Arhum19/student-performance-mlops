"""Do the students with a final grade of 0 change the model?

Each fold trains twice, with and without those students, and both versions are
scored on the same validation students. The locked test set is not used.

Run with:  python -m student_performance.zero_grades
"""
import json

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from . import data
from .config import load_config
from .evaluate import clip_grades, score
from .features import FEATURE_SETS, build_preprocessor
from .train import make_estimator


def main() -> dict:
    cfg = load_config()
    d, t = cfg["data"], cfg["training"]
    df, _ = data.clean(data.load_raw(cfg["paths"]["raw_data"]))
    train_df, _ = data.split(df, d["target"], d["pass_mark"], t["test_size"], t["random_seed"])
    y = train_df[d["target"]].to_numpy()
    folds = StratifiedKFold(t["cv_folds"], shuffle=True, random_state=t["random_seed"])
    result = {"training_students": len(train_df), "with_grade_0": int((y == 0).sum())}

    for name, columns in FEATURE_SETS.items():
        meta = json.loads((cfg["paths"]["models_dir"] / name / "metadata.json").read_text(encoding="utf-8"))
        predictions = {"zeros_kept": np.zeros(len(y)), "zeros_removed": np.zeros(len(y))}
        for fit, held_out in folds.split(train_df, y < d["pass_mark"]):
            for version, rows in (("zeros_kept", fit), ("zeros_removed", fit[y[fit] > 0])):
                estimator = make_estimator(meta["model"], t["random_seed"]).set_params(**meta["params"])
                model = Pipeline([("preprocess", build_preprocessor(columns)), ("model", estimator)])
                model.fit(train_df.iloc[rows][columns], y[rows])
                predictions[version][held_out] = clip_grades(model.predict(train_df.iloc[held_out][columns]))
        result[name] = {
            version: {
                "all_students": score(y, p, d["pass_mark"]),
                "mae_students_above_0": float(np.abs(y - p)[y > 0].mean()),
            }
            for version, p in predictions.items()
        }
    text = json.dumps(result, indent=2)
    (cfg["paths"]["reports_dir"] / "zero_grade_analysis.json").write_text(text, encoding="utf-8")
    print(text)
    return result


if __name__ == "__main__":
    main()
