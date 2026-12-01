FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY static ./static

# Download the data and train at build time so the image ships with its model and starts instantly.
RUN mkdir -p models reports && python -m production_estimator.train

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn production_estimator.api:app --host 0.0.0.0 --port ${PORT}"]
