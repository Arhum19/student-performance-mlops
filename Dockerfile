FROM python:3.15-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src GIT_PYTHON_REFRESH=quiet
WORKDIR /app

# Libraries first: this layer is only rebuilt when requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir uv==0.14.0 \
 && uv pip install --system --no-cache --only-binary :all: -r requirements.txt

COPY . .
CMD ["python", "-m", "student_performance.train"]
