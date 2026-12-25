"""FastAPI service.  Run with:  uvicorn student_performance.api:app"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from .config import load_config
from .features import CATEGORIES, NUMERIC_RANGES
from .logs import log_prediction, setup_logging
from .predictor import Predictor

CFG = load_config()
LOG_DIR = CFG["paths"]["raw_data"].parents[2] / CFG["logging"]["folder"]


class StudentBase(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored

    @model_validator(mode="after")
    def both_grades_or_none(self):
        if (self.G1 is None) != (self.G2 is None):
            raise ValueError("Give both G1 and G2, or leave both out")
        return self


# One field per input, built from the same rules used to check the training data.
_fields = {name: (Literal[tuple(values)], ...) for name, values in CATEGORIES.items()}
for _name, (_low, _high) in NUMERIC_RANGES.items():
    if _name in ("G1", "G2"):
        _fields[_name] = (int | None, Field(default=None, ge=_low, le=_high))
    elif _name != "G3":
        _fields[_name] = (int, Field(ge=_low, le=_high))
Student = create_model("Student", __base__=StudentBase, **_fields)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.log = setup_logging(LOG_DIR, CFG["logging"]["app_log"])
    app.state.predictor = Predictor(
        CFG["paths"]["models_dir"], CFG["data"]["pass_mark"], CFG["data"]["max_grade"]
    )
    versions = {n: m["version"] for n, m in app.state.predictor.metadata.items()}
    app.state.log.info("startup models=%s", versions)
    yield
    app.state.log.info("shutdown")


app = FastAPI(title="Student Grade Predictor", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    problems = [
        {"field": str(e["loc"][-1]) if len(e["loc"]) > 1 else "input", "problem": e["msg"]}
        for e in exc.errors()
    ]
    # Log which fields were wrong, not what was typed into them.
    request.app.state.log.warning("invalid_input fields=%s", [p["field"] for p in problems])
    return JSONResponse(status_code=422, content={"error": "Invalid input", "problems": problems})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    request.app.state.log.error("unexpected_error path=%s", request.url.path, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "Something went wrong. Please try again."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    keys = ("model", "version", "trained_at", "params", "test_metrics", "train_rows")
    return {n: {k: m[k] for k in keys} for n, m in request.app.state.predictor.metadata.items()}


@app.post("/predict")
def predict(student: Student, request: Request):
    inputs = student.model_dump(exclude_none=True)
    result = request.app.state.predictor.predict(inputs)
    log_prediction(LOG_DIR / CFG["logging"]["prediction_log"], inputs, result)
    request.app.state.log.info(
        "prediction set=%s v%s grade=%s at_risk=%s",
        result["feature_set"], result["model_version"], result["predicted_grade"], result["at_risk"],
    )
    return result
