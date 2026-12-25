import json

import pytest
from fastapi.testclient import TestClient

from student_performance import api

STUDENT = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T", "Medu": 2, "Fedu": 2,
    "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother", "traveltime": 1, "studytime": 2,
    "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "no", "nursery": "yes",
    "higher": "yes", "internet": "yes", "romantic": "no", "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1,
    "Walc": 2, "health": 4, "absences": 2, "G1": 11, "G2": 11,
}
EARLY = {k: v for k, v in STUDENT.items() if k not in ("G1", "G2")}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)  # keep test records out of the real log
    with TestClient(api.app, raise_server_exceptions=False) as c:
        c.log = tmp_path / "predictions.jsonl"
        yield c


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert set(client.get("/model-info").json()) == {"with_grades", "early_warning"}


def test_strong_and_weak_students(client):
    strong = client.post("/predict", json=STUDENT | {"G1": 17, "G2": 18}).json()
    weak = client.post("/predict", json=STUDENT | {"G1": 6, "G2": 6, "failures": 2}).json()
    assert 0 <= weak["predicted_grade"] < 10 < strong["predicted_grade"] <= 20
    assert weak["at_risk"] and not strong["at_risk"]
    assert weak["factors"][0]["factor"] == "G2" and weak["factors"][0]["effect"] < 0


def test_model_is_chosen_from_the_grades_given(client):
    assert client.post("/predict", json=STUDENT).json()["feature_set"] == "with_grades"
    assert client.post("/predict", json=EARLY).json()["feature_set"] == "early_warning"


@pytest.mark.parametrize("change", [{"G1": 0, "G2": 0}, {"absences": 0}, {"absences": 93}])
def test_edge_cases_give_a_valid_grade(client, change):
    response = client.post("/predict", json=STUDENT | change)
    assert response.status_code == 200 and 0 <= response.json()["predicted_grade"] <= 20


@pytest.mark.parametrize(
    "body, field",
    [
        (STUDENT | {"G1": 25}, "G1"),
        (STUDENT | {"absences": -1}, "absences"),
        (STUDENT | {"school": "XYZ"}, "school"),
        (STUDENT | {"age": "abc"}, "age"),
        (STUDENT | {"nickname": "x"}, "nickname"),
        ({k: v for k, v in STUDENT.items() if k != "age"}, "age"),
        (EARLY | {"G1": 10}, "input"),
    ],
)
def test_invalid_input_is_rejected_and_not_logged(client, body, field):
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["problems"][0]["field"] == field
    assert not client.log.exists()


def test_prediction_is_logged(client):
    client.post("/predict", json=STUDENT)
    record = json.loads(client.log.read_text())
    assert record["inputs"] == STUDENT and record["model_version"] and "time" in record


def test_unexpected_error_hides_details(client, monkeypatch):
    def broken(_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(api.app.state.predictor, "predict", broken)
    response = client.post("/predict", json=STUDENT)
    assert response.status_code == 500 and "secret" not in response.text
