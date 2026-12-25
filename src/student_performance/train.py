"""Stages 6-9: compare models, pick one per feature set, test it once, save it.

Run with:  python -m student_performance.train
"""
import hashlib
import json
import logging
import platform
from datetime import datetime, timezone

import joblib
import mlflow
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from . import data
from .config import load_config
from .evaluate import clip_grades, score
from .features import CATEGORIES, FEATURE_SETS, build_preprocessor

log = logging.getLogger("train")


def make_estimator(name: str, seed: int):
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(random_state=seed),
    }[name]


def compare_models(train_df: pd.DataFrame, columns: list[str], cfg: dict):
    """Cross-validate the baseline and every candidate on the training data only."""
    target, pass_mark = cfg["data"]["target"], cfg["data"]["pass_mark"]
    t = cfg["training"]
    X, y = train_df[columns], train_df[target]
    folds = StratifiedKFold(t["cv_folds"], shuffle=True, random_state=t["random_seed"])
    splits = list(folds.split(X, y < pass_mark))

    def cv_scores(model):
        predictions = cross_val_predict(model, X, y, cv=splits, n_jobs=t["n_jobs"])
        return score(y, clip_grades(predictions, cfg["data"]["max_grade"]), pass_mark)

    results = {
        "baseline_mean": {"params": {}, "cv": cv_scores(DummyRegressor()), "model": None}
    }
    for name, grid in cfg["models"].items():
        pipeline = Pipeline(
            [
                ("preprocess", build_preprocessor(columns)),
                ("model", make_estimator(name, t["random_seed"])),
            ]
        )
        search = GridSearchCV(
            pipeline,
            {f"model__{key}": values for key, values in grid.items()},
            scoring="neg_mean_absolute_error",
            cv=splits,
            n_jobs=t["n_jobs"],
        ).fit(X, y)
        results[name] = {
            "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            "cv": cv_scores(search.best_estimator_),
            "model": search.best_estimator_,  # already refitted on all training rows
        }
        log.info("%s cv=%s", name, {k: round(v, 3) for k, v in results[name]["cv"].items()})
    return results


def typical_values(train_df: pd.DataFrame, columns: list[str]) -> dict:
    """Most common category or middle number, used to explain predictions."""
    return {
        c: train_df[c].mode()[0] if c in CATEGORIES else int(train_df[c].median()) for c in columns
    }


def main() -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = load_config()
    paths, d, t = cfg["paths"], cfg["data"], cfg["training"]

    df, removed = data.clean(data.load_raw(paths["raw_data"]))
    log.info("Cleaning removed %s", removed)
    data.validate(df, d["expected_rows"], d["expected_columns"])
    train_df, test_df = data.split(df, d["target"], d["pass_mark"], t["test_size"], t["random_seed"])
    paths["processed_dir"].mkdir(parents=True, exist_ok=True)
    train_df.to_csv(paths["processed_dir"] / "train.csv", index=False)
    test_df.to_csv(paths["processed_dir"] / "test.csv", index=False)
    # Hash the values, not the file, so Windows/Linux line endings do not matter.
    data_hash = hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    client = mlflow.MlflowClient()
    summary = {}

    for set_name, columns in FEATURE_SETS.items():
        log.info("Feature set: %s (%d columns)", set_name, len(columns))
        results = compare_models(train_df, columns, cfg)
        # Lowest cross-validated MAE wins. The test set plays no part in this choice.
        best = min((n for n in results if results[n]["model"]), key=lambda n: results[n]["cv"]["mae"])
        predictions = clip_grades(results[best]["model"].predict(test_df[columns]), d["max_grade"])
        test_scores = score(test_df[d["target"]], predictions, d["pass_mark"])
        version = None

        for name, result in results.items():
            with mlflow.start_run(run_name=f"{set_name}-{name}"):
                mlflow.set_tags({"feature_set": set_name, "model": name, "selected": name == best})
                mlflow.log_params({**result["params"], "seed": t["random_seed"], "data_sha256": data_hash[:16]})
                mlflow.log_metrics({f"cv_{k}": v for k, v in result["cv"].items()})
                if name == best:
                    mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
                    example = train_df[columns].head(5)
                    info = mlflow.sklearn.log_model(
                        result["model"],
                        name="model",
                        signature=infer_signature(example, result["model"].predict(example)),
                        registered_model_name=f"student-grade-{set_name}",
                        serialization_format="cloudpickle",
                    )
                    version = int(info.registered_model_version)
                    client.set_registered_model_alias(f"student-grade-{set_name}", "champion", version)

        metadata = {
            "feature_set": set_name,
            "model": best,
            "version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "params": results[best]["params"],
            "features": columns,
            "typical_values": typical_values(train_df, columns),
            "cv_metrics": results[best]["cv"],
            "test_metrics": test_scores,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "data_sha256": data_hash,
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        }
        folder = paths["models_dir"] / set_name
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(results[best]["model"], folder / "model.joblib", compress=3)
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        summary[set_name] = {
            "selected": best,
            "cv": {n: r["cv"] for n, r in results.items()},
            "test": test_scores,
        }
        log.info("Selected %s v%s test=%s", best, version, {k: round(v, 3) for k, v in test_scores.items()})

    paths["reports_dir"].mkdir(exist_ok=True)
    (paths["reports_dir"] / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
