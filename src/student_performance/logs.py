"""Application log (readable text) and prediction log (one JSON record per line)."""
import json
import logging
import threading
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

_write_lock = threading.Lock()


def setup_logging(folder: Path, filename: str) -> logging.Logger:
    folder.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("student_performance")
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (
            logging.StreamHandler(),
            RotatingFileHandler(folder / filename, maxBytes=1_000_000, backupCount=3, encoding="utf-8"),
        ):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_prediction(path: Path, inputs: dict, result: dict) -> None:
    """Saved for the drift check. The form never asks for a name or student ID."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "feature_set": result["feature_set"],
        "model_version": result["model_version"],
        "inputs": inputs,
        "predicted_grade": result["predicted_grade"],
        "at_risk": result["at_risk"],
    }
    with _write_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
