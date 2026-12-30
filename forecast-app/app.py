"""TimesFM 2.5 forecasting web app."""
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

MODEL_ID = os.getenv("MODEL_ID", "google/timesfm-2.5-200m-pytorch")
MAX_CONTEXT, MAX_HORIZON = 1024, 256
MAX_BODY = 1_000_000  # bytes

lock = threading.Lock()  # one inference at a time per process


def load_model():
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(MODEL_ID)
    model.compile(timesfm.ForecastConfig(
        max_context=MAX_CONTEXT,
        max_horizon=MAX_HORIZON,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    ))
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(title="Forecast app", lifespan=lifespan)


@app.middleware("http")
async def limit_body(request: Request, call_next):
    if request.method == "POST":
        if len(await request.body()) > MAX_BODY:
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Request too large"}, status_code=413)
    return await call_next(request)


Value = Annotated[float, Field(allow_inf_nan=False)]


class ForecastRequest(BaseModel):
    values: list[Value] = Field(min_length=8, max_length=20_000)
    horizon: int = Field(ge=1, le=MAX_HORIZON)


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    series = np.asarray(req.values[-MAX_CONTEXT:], dtype=np.float32)
    if not np.isfinite(series).all():
        raise HTTPException(422, "Values are out of range")
    with lock:
        point, quantiles = app.state.model.forecast(req.horizon, [series])
    # quantiles[..., 0] is the mean; 1..9 are the 10th..90th percentiles
    return {
        "forecast": point[0].tolist(),
        "lower": quantiles[0, :, 1].tolist(),
        "upper": quantiles[0, :, 9].tolist(),
    }
