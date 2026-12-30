# Forecast app (FastAPI + TimesFM 2.5)

## Run locally (Python 3.10+)
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app:app --port 8000
Open http://localhost:8000. The first start downloads the model weights.

## Docker
    docker build -t forecast-app .
    docker run -p 8000:8000 forecast-app

## Google Cloud Run
    gcloud run deploy forecast-app --source . --region asia-south1 \
      --memory 4Gi --cpu 2 --concurrency 4 --max-instances 2 --no-allow-unauthenticated
The service is private. Add authentication and rate limiting before making it public.

## Tests
    pip install pytest httpx && python -m pytest

## Model license
TimesFM 2.5 weights are Apache-2.0. TimesFM 3.0 downloaded weights are non-commercial only.
