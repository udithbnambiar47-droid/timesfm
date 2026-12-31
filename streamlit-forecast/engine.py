"""Model backends, anomaly detection and LoRA fine-tuning. No Streamlit here."""
import importlib.util
import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np

MAX_CONTEXT, MAX_HORIZON = 1024, 128
BACKENDS = {
    "torch25": "TimesFM 2.5 (PyTorch)",
    "flax25": "TimesFM 2.5 (Flax)",
    "torch30": "TimesFM 3.0 (PyTorch)",
    "mlx30": "TimesFM 3.0 (MLX, Apple silicon)",
    "bigquery": "TimesFM 3.0 (BigQuery)",
}


def flax_available():
    return importlib.util.find_spec("flax") is not None


def mlx_available():
    return importlib.util.find_spec("mlx") is not None


def fill_gaps(x):
    """Linear interpolation of missing values in one series."""
    x = np.array(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    if bad.all():
        raise ValueError("A target column has no numbers.")
    x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
    return x.astype(np.float32)


def load_model(backend, bq=None):
    if backend == "torch25":
        return compile_25(load_torch25())
    if backend == "flax25":
        import timesfm

        return compile_25(timesfm.TimesFM_2p5_200M_flax.from_pretrained(
            "google/timesfm-2.5-200m-flax"))
    if backend == "torch30":
        from timesfm3 import TimesFM3Forecaster

        return TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    if backend == "mlx30":
        from timesfm3.mlx.timesfm3_forecaster import TimesFM3Forecaster

        return TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch")
    if backend == "bigquery":
        from google.cloud import bigquery
        from google.oauth2 import service_account
        from timesfm3.bigquery.timesfm3_forecaster import TimesFM3Forecaster

        creds = service_account.Credentials.from_service_account_info(
            bq["account"], scopes=["https://www.googleapis.com/auth/cloud-platform"])
        client = bigquery.Client(project=creds.project_id, credentials=creds,
                                 location=bq["location"])
        return TimesFM3Forecaster(project=creds.project_id, location=bq["location"],
                                  client=client, query_timeout=300)
    raise ValueError(f"Unknown backend: {backend}")


def load_torch25(path=None):
    """Load 2.5 without first building a randomly filled copy (saves ~1.5 GB)."""
    import timesfm
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = path or hf_hub_download("google/timesfm-2.5-200m-pytorch",
                                   "model.safetensors")
    with torch.device("meta"):
        model = timesfm.TimesFM_2p5_200M_torch()
    model.model.load_state_dict(load_file(path), strict=True, assign=True)
    model.model.eval()
    return model


def compile_25(model):
    import timesfm

    model.compile(timesfm.ForecastConfig(
        max_context=MAX_CONTEXT, max_horizon=MAX_HORIZON, normalize_inputs=True,
        use_continuous_quantile_head=True, force_flip_invariance=True,
        infer_is_positive=True, fix_quantile_crossing=True,
        return_backcast=True,  # required for covariates
    ))
    return model


def forecast(model, backend, targets, horizon, past=None, future=None, level=0.8):
    """targets: (series, time). past: {name: (time,)}. future: {name: (time+horizon,)}.

    Returns one dict per series with 'point', 'low', 'high' and, for local
    backends, 'quantiles' (horizon, 9) for the 10th..90th percentiles.
    """
    targets = np.stack([fill_gaps(t) for t in np.atleast_2d(targets)])
    past, future = past or {}, future or {}
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"Horizon must be 1 to {MAX_HORIZON}.")
    length = targets.shape[1]
    for name, v in {**past, **future}.items():
        need = length + (horizon if name in future else 0)
        v = np.asarray(v)
        if len(v) != need:
            raise ValueError(f"Covariate '{name}' needs {need} values.")
        if v.dtype.kind in "fiu" and not np.isfinite(v).all():
            raise ValueError(f"Covariate '{name}' has missing values.")

    if backend in ("torch25", "flax25"):
        return _forecast_25(model, targets, horizon, past, future)

    def stack(d):
        if not d:
            return None
        try:
            return np.stack([np.asarray(v, dtype=np.float32) for v in d.values()])
        except ValueError:
            raise ValueError("This backend needs numeric covariates.") from None

    context = targets[0] if len(targets) == 1 else targets
    kwargs = dict(past_only_covariates=stack(past), past_future_covariates=stack(future),
                  make_positive=bool((targets >= 0).all()))
    if backend == "bigquery":
        out = model.predict(context, horizon, confidence_level=level, **kwargs)
        point = np.atleast_2d(out.forecast)
        low = np.atleast_2d(out.prediction_interval_lower_bound)
        high = np.atleast_2d(out.prediction_interval_upper_bound)
        return [dict(point=p, low=l, high=h, quantiles=None)
                for p, l, h in zip(point, low, high)]
    out = model.predict(context, horizon, return_quantiles=True, **kwargs)
    point = np.atleast_2d(out.forecast)
    q = np.asarray(out.quantiles).reshape(len(point), horizon, 9)
    return [dict(point=p, low=x[:, 0], high=x[:, 8], quantiles=x)
            for p, x in zip(point, q)]


def _forecast_25(model, targets, horizon, past, future):
    if past:
        raise ValueError("TimesFM 2.5 only takes covariates whose future is known.")
    results = []
    for series in targets:
        series = series[-MAX_CONTEXT:]
        if future:
            numeric, categorical = {}, {}
            for name, v in future.items():
                v = np.asarray(v)[-(len(series) + horizon):]
                (numeric if v.dtype.kind in "fiu" else categorical)[name] = [v.tolist()]
            point, q = model.forecast_with_covariates(
                inputs=[series.tolist()],
                dynamic_numerical_covariates=numeric or None,
                dynamic_categorical_covariates=categorical or None,
                xreg_mode="xreg + timesfm", ridge=0.1, force_on_cpu=True)
            point, q = np.asarray(point[0]), np.asarray(q[0])
        else:
            point, q = model.forecast(MAX_HORIZON, [series])
            point = point[0][-MAX_HORIZON:][:horizon]
            q = q[0][-MAX_HORIZON:][:horizon]
        q = q[:, 1:]  # column 0 is the mean
        results.append(dict(point=point, low=q[:, 0], high=q[:, 8], quantiles=q))
    return results


def history_anomalies(values):
    """Repo method, phase 1: linear detrend, then z-score of the residuals."""
    values = fill_gaps(values).astype(np.float64)
    idx = np.arange(len(values))
    residual = values - np.polyval(np.polyfit(idx, values, 1), idx)
    std = residual.std()
    z = residual / std if std > 1e-9 else np.zeros_like(residual)
    return z, np.where(abs(z) >= 3, "CRITICAL",
                       np.where(abs(z) >= 2, "WARNING", "NORMAL"))


def recent_anomalies(model, backend, values, window):
    """Phase 2: forecast the last `window` points and compare with what happened."""
    values = fill_gaps(values)
    context, actual = values[:-window], values[-window:]
    if len(context) < 8:
        raise ValueError("Need at least 8 values before the checked window.")
    outer = forecast(model, backend, context, window, level=0.8)[0]
    if outer["quantiles"] is None:  # BigQuery gives one interval per query
        inner = forecast(model, backend, context, window, level=0.6)[0]
        low60, high60 = inner["low"], inner["high"]
    else:
        low60, high60 = outer["quantiles"][:, 1], outer["quantiles"][:, 7]
    severity = np.where(
        (actual < outer["low"]) | (actual > outer["high"]), "CRITICAL",
        np.where((actual < low60) | (actual > high60), "WARNING", "NORMAL"))
    return actual, outer, severity


def finetune(values, horizon, context_len=64, steps=30, lr=1e-4, model=None, progress=None):
    """LoRA fine-tuning (as in the repo example). The last `horizon` values are held out."""
    import torch
    from peft import LoraConfig, get_peft_model

    values = fill_gaps(values)
    train, truth = values[:-horizon], values[-horizon:]
    if horizon > MAX_HORIZON or context_len % 32:
        raise ValueError("Bad horizon or context length.")
    if len(train) < context_len + horizon:
        raise ValueError(
            f"Fine-tuning needs at least {context_len + 2 * horizon} values.")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    if model is None:
        from transformers import TimesFm2_5ModelForPrediction

        model = TimesFm2_5ModelForPrediction.from_pretrained(
            "google/timesfm-2.5-200m-transformers")
    model = model.float().eval()
    test = [torch.tensor(train[-context_len:])]

    def predict(m):
        with torch.no_grad():
            out = m(past_values=test, forecast_context_len=context_len)
        return out.mean_predictions[0, :horizon].numpy().copy()

    before = predict(model)
    model = get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.05, bias="none", target_modules="all-linear"))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    last = len(train) - context_len - horizon
    for step in range(steps):
        starts = rng.integers(0, last + 1, size=4)
        ctx = [torch.tensor(train[s:s + context_len]) for s in starts]
        tgt = torch.stack([torch.tensor(train[s + context_len:s + context_len + horizon])
                           for s in starts])
        loss = model(past_values=ctx, future_values=tgt,
                     forecast_context_len=context_len).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        if progress:
            progress((step + 1) / steps)
    model.eval()
    after = predict(model)

    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(buffer, "w") as z:
        model.save_pretrained(folder)
        for f in Path(folder).iterdir():
            z.write(f, f.name)
    return dict(truth=truth, before=before, after=after, adapter=buffer.getvalue())
