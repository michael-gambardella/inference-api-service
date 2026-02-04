# Minimal model inference API — Red Hat MVP
# Build: docker build -t inference-api .
# Run:   docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts inference-api

FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY app/ ./app/
COPY artifacts/ ./artifacts/

# Default: run uvicorn; override MODEL_PATH if artifact is mounted elsewhere
ENV HOST=0.0.0.0
ENV PORT=8000
ENV MODEL_PATH=/app/artifacts/model.joblib

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
