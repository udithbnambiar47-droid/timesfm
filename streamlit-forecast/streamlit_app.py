"""TimesFM 2.5 forecasting app for Streamlit."""
import re
import threading

import numpy as np
import pandas as pd
import streamlit as st

MODEL_ID = "google/timesfm-2.5-200m-pytorch"
MAX_CONTEXT, MAX_HORIZON, MAX_VALUES = 1024, 256, 20_000


@st.cache_resource(show_spinner="Loading model (first run takes a while)…")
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
    return model, threading.Lock()


st.title("Time series forecast")
text = st.text_area(
    "At least 8 numbers, oldest first",
    "112,118,132,129,121,135,148,148,136,119,104,118,115,126,141,135,125,149,170,170,158,133,114,140",
    max_chars=300_000,
)
horizon = st.number_input("Steps ahead", 1, MAX_HORIZON, 12)

if st.button("Forecast"):
    try:
        values = np.array(
            [float(t) for t in re.split(r"[\s,;]+", text) if t], dtype=np.float32
        )
    except ValueError:
        values = np.array([])
    if not 8 <= len(values) <= MAX_VALUES or not np.isfinite(values).all():
        st.error(f"Enter between 8 and {MAX_VALUES:,} valid numbers.")
        st.stop()

    model, lock = load_model()
    with lock:
        point, q = model.forecast(int(horizon), [values[-MAX_CONTEXT:]])

    n = len(values)
    history = pd.DataFrame({"History": values}, index=range(1, n + 1))
    future = pd.DataFrame(
        {"Forecast": point[0], "Low (10%)": q[0, :, 1], "High (90%)": q[0, :, 9]},
        index=range(n + 1, n + int(horizon) + 1),
    )
    st.line_chart(pd.concat([history, future]))
    st.dataframe(future)
    st.download_button("Download CSV", future.to_csv(index_label="step"), "forecast.csv")
