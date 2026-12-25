# Student Academic Performance Prediction System with an MLOps Pipeline

A web app that predicts a secondary school student's final grade (G3, 0 to 20), marks the student as **at risk** when the prediction is below 10, and shows the main factors behind the result. It helps a teacher decide who to talk to first. It must not be used to make decisions about a student on its own.

## Run it

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and [Git](https://git-scm.com/downloads). Everything else, including Python 3.15, is inside the Docker image.

1. Open Docker Desktop and wait until it says it is running.
2. Get the code (first time only):

   ```
   git clone https://github.com/Arhum19/student-performance-mlops.git
   cd student-performance-mlops
   ```

3. Start the app. The first build downloads the libraries, so it takes several minutes.

   ```
   docker compose up -d --build
   ```

4. Open the web page: http://localhost:8501

| What | Address |
|---|---|
| Web page | http://localhost:8501 |
| API documentation | http://localhost:8010/docs |
| MLflow experiments | http://localhost:5000 (empty until you train on your machine) |

Next time, `docker compose up -d` is enough. To stop everything, run `docker compose down`.

### Try it

| Student | Enter | Result |
|---|---|---|
| At risk | G1 = 8, G2 = 9, absences = 10, past failures = 1 | 9.4, at risk |
| Early warning | choose "Not yet", absences = 10, past failures = 1 | 9.4, at risk, with a warning that this estimate is weak |

Leave the other fields as they are.

### If something goes wrong

| Problem | Fix |
|---|---|
| `cannot connect to the Docker daemon` | Open Docker Desktop and wait until it is running |
| `port is already allocated` | Another program uses 8501, 8010 or 5000. Close it, or change the first number under `ports` in `docker-compose.yml` |
| "The prediction service is not reachable" | Run `docker compose up -d`, then try again |
| Something else | Run `docker compose logs api` to see the error |

## How it works

![At-risk student on the web page](docs/screenshots/02_at_risk.png)

![System architecture](docs/system_architecture.png)

The full [pipeline diagram](docs/pipeline_diagram.png) and more [screenshots](docs/screenshots) are in `docs/`.

There are two models, because a teacher can be in two situations. The API picks one from the grades it is given.

| Model | Used when | Algorithm |
|---|---|---|
| `with_grades` | G1 and G2 are known | Gradient Boosting |
| `early_warning` | no grades exist yet | Random Forest |

**Factors.** For each input, the app swaps the student's value for a typical student's value and measures how much the prediction moves. This shows what the model learned, not proven causes.

## Commands

Build the image first (`docker compose build`), then:

| Task | Command |
|---|---|
| Train, compare and version the models | `docker compose run --rm tools python -m student_performance.train` |
| Draw the charts | `docker compose run --rm tools python -m student_performance.eda` |
| Run the tests | `docker compose run --rm tools python -m pytest` |
| Check the prediction log for drift | `docker compose run --rm tools python -m student_performance.drift` |
| Drift demo (simulated data) | `docker compose run --rm tools python -m student_performance.drift --demo` |
| Bad-data demo (simulated data) | `docker compose run --rm tools python -m student_performance.demo_bad_data` |
| Effect of the grade-0 students | `docker compose run --rm tools python -m student_performance.zero_grades` |

After retraining, run `docker compose restart api` to load the new version.

## Dataset

`data/raw/student-por.csv`: 649 students, 33 columns, from the [UCI Student Performance dataset](https://doi.org/10.24432/C5TG7T) (P. Cortez, CC BY 4.0). The file is included and never modified. To download it again, take `student-por.csv` from the zip on the UCI page.

Cleaning looks for missing values, duplicates, out-of-range numbers and unknown categories. The original file has none, so no rows were removed.

## Results

Three algorithms were compared with 5-fold cross-validation on 519 training students. The lowest average error (MAE) won. The winners were then scored on 130 locked test students, 20 of them at risk.

| Cross-validated MAE | With G1 and G2 | Without |
|---|---|---|
| Guess the average | 2.36 | 2.36 |
| Linear Regression | 0.86 | 2.00 |
| Random Forest | 0.79 | **1.94** |
| Gradient Boosting | **0.76** | 1.94 |

| Test set | With G1 and G2 | Without |
|---|---|---|
| MAE | 0.92 | 2.21 |
| RMSE | 1.48 | 3.10 |
| R² | 0.83 | 0.24 |
| At-risk recall | 0.90 (18 of 20) | 0.30 (6 of 20) |
| At-risk precision | 0.58 | 0.40 |
| At-risk F1 | 0.71 | 0.34 |

### Limitations

- The early-warning model misses the project's recall target of 0.70. An "on track" result from it is weak evidence.
- The test set has only 20 at-risk students, so recall can shift a lot with a few students.
- The main model underestimates top students: with G1 and G2 both 20 it predicts 16.95.
- The data covers two schools in one country. The models should not be used elsewhere without new data.
- Eleven training students have a final grade of 0. Removing them raised the main model's cross-validated MAE from 0.76 to 0.81, so they were kept.

## Versions, logs and monitoring

- **Models:** each training run registers a new version in MLflow. The current one is exported to `models/`, where `metadata.json` records its settings, scores, data fingerprint and library versions.
- **Logs:** `logs/app.log` holds startup, predictions, invalid input and errors. `logs/predictions.jsonl` holds inputs and results for the drift check. No names or student IDs are collected, and logs are not committed.
- **Drift:** the check compares logged inputs with the training data (Population Stability Index). It needs at least 100 predictions and suggests retraining when 3 or more inputs have changed a lot.

## Project layout

```
app/streamlit_app.py          web page
config/config.yaml            all settings
data/raw/                     original dataset
models/                       current models and their metadata
reports/                      charts, metrics, demo outputs
docs/                         diagrams and screenshots
src/student_performance/
  data.py  features.py        cleaning, checks, split, preprocessing
  train.py  evaluate.py       model comparison, metrics, MLflow
  predictor.py  api.py        prediction and the FastAPI service
  logs.py  drift.py           logging and monitoring
  eda.py  zero_grades.py  demo_bad_data.py
tests/                        pytest tests, including a model quality gate
```

## Environment

Python 3.15 in Docker. Exact library versions are pinned in `requirements.txt`, generated from `requirements.in`. GitHub Actions builds the image and runs the tests on every push to `main`.

**Status:** implemented as described above. Online hosting is pending.

## AI disclosure

Claude (Anthropic) was used to help write the code, tests and documentation. All results come from running the code in this repository.
