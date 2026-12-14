FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY . .

# CSV передаётся при запуске контейнера через папку data/processed.
CMD ["python", "train.py", "--input", "/app/data/model_input.csv", "--audit", "/app/data/audit_input.csv", "--output", "/app/artifacts", "--report", "/app/reports/model"]
