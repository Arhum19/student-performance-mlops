"""Loads the saved models and turns one student's details into a prediction."""
import json
from pathlib import Path

import joblib
import pandas as pd

from .evaluate import clip_grades
from .features import FEATURE_SETS


class Predictor:
    def __init__(self, models_dir: Path, pass_mark: float, max_grade: float):
        self.pass_mark, self.max_grade = pass_mark, max_grade
        self.models, self.metadata = {}, {}
        for name in FEATURE_SETS:
            folder = models_dir / name
            self.models[name] = joblib.load(folder / "model.joblib")
            self.metadata[name] = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))

    def predict(self, student: dict, top_factors: int = 5) -> dict:
        # Both period grades present -> main model. No grades yet -> early-warning model.
        name = "with_grades" if student.get("G1") is not None else "early_warning"
        meta = self.metadata[name]
        row = {column: student[column] for column in meta["features"]}
        typical = meta["typical_values"]

        # Row 0 is the student. Each further row swaps ONE value for the typical
        # student's value; how much the prediction moves is that factor's effect.
        changed = [c for c in row if row[c] != typical[c]]
        rows = pd.DataFrame([row] + [{**row, c: typical[c]} for c in changed])
        grades = clip_grades(self.models[name].predict(rows[meta["features"]]), self.max_grade)
        effects = [
            {"factor": c, "value": row[c], "typical_value": typical[c], "effect": round(float(grades[0] - g), 2)}
            for c, g in zip(changed, grades[1:])
        ]
        effects = sorted((e for e in effects if e["effect"]), key=lambda e: -abs(e["effect"]))

        return {
            "predicted_grade": round(float(grades[0]), 2),
            "at_risk": bool(grades[0] < self.pass_mark),
            "pass_mark": self.pass_mark,
            "factors": effects[:top_factors],
            "feature_set": name,
            "model_name": meta["model"],
            "model_version": meta["version"],
            "trained_at": meta["trained_at"],
        }
