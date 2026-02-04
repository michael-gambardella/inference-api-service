# Inference API — Red Hat AI MVP

Minimal model inference REST API: FastAPI service that loads a scikit-learn model artifact and exposes `/health` and `/predict`. Suited for demos and portfolio use (e.g. Red Hat AI platform–style components).

## Features

- **REST API**: `GET /api/v1/health`, `POST /api/v1/predict`
- **Config**: Environment-based (e.g. `MODEL_PATH`, `PORT`)
- **Structure**: Clear separation of API, services, and config; dependency injection for the inference service
- **Tests**: Unit tests for inference service and API (pytest + TestClient)
- **Docker**: Optional Dockerfile for containerized runs

## Project layout

```
red-hat-project/
├── app/
│   ├── __init__.py
│   ├── config.py          # Settings from env
│   ├── main.py            # FastAPI app
│   ├── api/
│   │   ├── deps.py        # DI: get_inference_service
│   │   └── routes.py     # /health, /predict
│   ├── models/
│   │   └── schemas.py    # Pydantic request/response
│   └── services/
│       └── inference.py  # Load model, predict
├── artifacts/
│   └── model.joblib      # Created by scripts/train_model.py
├── scripts/
│   └── train_model.py    # Train and save Iris classifier
├── tests/
│   ├── conftest.py
│   ├── test_inference_service.py
│   └── test_api.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Setup (step by step)

### 1. Clone and enter project

```bash
cd /path/to/red-hat-project
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train and save the model artifact

```bash
python -m scripts.train_model
```

This writes `artifacts/model.joblib` (Iris classifier). The API expects this path by default (override with `MODEL_PATH`).

### 5. Run the API

```bash
uvicorn app.main:app --reload
```

- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/api/v1/health

### 6. Run tests

```bash
pytest
# With coverage:
pytest --cov=app --cov-report=term-missing
```

### 7. (Optional) Run with Docker

```bash
# Build (after training so artifacts/model.joblib exists)
docker build -t inference-api .

# Run
docker run -p 8000:8000 inference-api
```

**Test the container:** open http://localhost:8000/docs or run:

```bash
curl http://localhost:8000/api/v1/health
curl -X POST http://localhost:8000/api/v1/predict -H "Content-Type: application/json" -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

Or mount an artifact from the host (use image without baking the model in):

```bash
docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" inference-api
```

## Environment variables

| Variable     | Default                    | Description            |
| ------------ | -------------------------- | ---------------------- |
| `MODEL_PATH` | `./artifacts/model.joblib` | Path to the model file |
| `HOST`       | `0.0.0.0`                  | Bind host for uvicorn  |
| `PORT`       | `8000`                     | Bind port              |
| `LOG_LEVEL`  | `info`                     | Logging level          |

## API usage

**Health**

```bash
curl http://localhost:8000/api/v1/health
```

**Predict** (Iris: 4 features per sample)

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

## License

MIT.
