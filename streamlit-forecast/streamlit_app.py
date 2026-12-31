"""Streamlit front end for TimesFM."""
import hmac
import traceback

import numpy as np
import pandas as pd
import streamlit as st

import engine

MAX_ROWS = 20_000
st.set_page_config(page_title="TimesFM forecaster", layout="wide")


@st.cache_resource(max_entries=1, show_spinner="Loading model (first run takes a while)…")
def get_model(backend, _bq):
    return engine.load_model(backend, _bq)


@st.cache_data
def sample_data():
    t = np.arange(132)
    promo = (t % 9 == 0).astype(int)
    sales = 200 + t + 30 * np.sin(2 * np.pi * t / 12) + 40 * promo
    sales += np.random.default_rng(0).normal(0, 5, len(t))
    df = pd.DataFrame({"sales": sales.round(1), "promo": promo})
    df.loc[120:, "sales"] = np.nan  # future rows: promo is planned, sales unknown
    return df


def bigquery_settings():
    """BigQuery costs money, so it needs credentials and a password in secrets."""
    try:
        account = dict(st.secrets["gcp_service_account"])
        password = str(st.secrets["app_password"])
        location = str(st.secrets.get("bq_location", "US"))
    except Exception:
        return None, None
    return {"account": account, "location": location}, password


# ---- sidebar ----
bq, password = bigquery_settings()
available = {"mlx30": engine.mlx_available(), "flax25": engine.flax_available()}
options = [k for k in engine.BACKENDS if available.get(k, True)]
backend = st.sidebar.selectbox("Model", options, format_func=engine.BACKENDS.get)
ready = True
if backend in ("torch30", "mlx30"):
    st.sidebar.warning("TimesFM 3.0 downloaded weights are for non-commercial, "
                       "non-production use only.")
    ready = st.sidebar.checkbox("My use is non-commercial")
if backend == "bigquery":
    if bq is None:
        st.sidebar.error("BigQuery is not set up. See the README.")
        ready = False
    else:
        typed = st.sidebar.text_input("App password", type="password")
        ready = hmac.compare_digest(typed.encode(), password.encode())
horizon = st.sidebar.slider("Steps ahead", 1, engine.MAX_HORIZON, 12)

# ---- data ----
st.title("TimesFM forecaster")
file = st.file_uploader("CSV, oldest row first (leave empty to use sample data)", "csv")
try:
    df = pd.read_csv(file, nrows=MAX_ROWS + 1) if file else sample_data()
except Exception:
    st.error("Could not read that CSV.")
    st.stop()
if len(df) > MAX_ROWS:
    st.error(f"Use at most {MAX_ROWS:,} rows.")
    st.stop()
numeric = list(df.select_dtypes("number").columns)
if not numeric:
    st.error("The CSV needs at least one numeric column.")
    st.stop()

multi = backend in ("torch30", "mlx30", "bigquery")
if multi:
    names = st.multiselect("Columns to forecast", numeric, numeric[:1], max_selections=8)
else:
    names = [st.selectbox("Column to forecast", numeric)]
if not names:
    st.stop()
others = [c for c in df.columns if c not in names]
future_cols = st.multiselect(
    "Covariates with known future values (add rows with the target left blank)", others)
past_cols = []
if multi:
    past_cols = st.multiselect(
        "Covariates known only for the past", [c for c in others if c not in future_cols])

filled = df[names].notna().any(axis=1)
if not filled.any():
    st.error("The target column is empty.")
    st.stop()
length = int(np.flatnonzero(filled)[-1]) + 1
targets = df[names].iloc[:length].to_numpy(dtype=float).T
st.caption(f"{length} rows of history, {len(df) - length} future rows")


def inputs():
    if future_cols and len(df) < length + horizon:
        raise ValueError(f"Known-future covariates need {horizon} rows after the history.")
    past = {c: df[c].iloc[:length].to_numpy() for c in past_cols}
    future = {c: df[c].iloc[:length + horizon].to_numpy() for c in future_cols}
    return past, future


def model():
    return get_model(backend, bq)


def frame(columns, start):
    n = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=range(start, start + n))


def run(action):
    """Show a readable message instead of a traceback."""
    if not ready:
        st.error("Complete the model settings in the sidebar first.")
        return
    try:
        action()
    except ValueError as e:
        st.error(str(e))
    except Exception as e:
        detail = f": {e}" if isinstance(e, KeyError) else ""
        st.error(f"The model could not run ({type(e).__name__}{detail}). Check the app logs.")
        traceback.print_exc()


forecast_tab, anomaly_tab, tune_tab = st.tabs(["Forecast", "Anomalies", "Fine-tune"])

with forecast_tab:
    if st.button("Forecast"):
        def show():
            past, future = inputs()
            results = engine.forecast(model(), backend, targets, horizon, past, future)
            for name, series, r in zip(names, targets, results):
                st.subheader(name)
                table = frame({"Forecast": r["point"], "Low (10%)": r["low"],
                               "High (90%)": r["high"]}, length + 1)
                st.line_chart(pd.concat([frame({"History": series}, 1), table]))
                st.dataframe(table)
                st.download_button("Download CSV", table.to_csv(index_label="row"),
                                   f"forecast_{len(name)}_{names.index(name)}.csv",
                                   key=f"dl_{name}", on_click="ignore")
        run(show)

with anomaly_tab:
    column = st.selectbox("Column to check", names)
    window = st.slider("Recent points to test against the forecast", 4, 64, 12)
    if st.button("Find anomalies"):
        def show():
            series = targets[names.index(column)]
            z, level = engine.history_anomalies(series)
            st.write("**Whole history** (distance from the linear trend)")
            table = frame({"value": series, "z-score": z.round(2), "severity": level}, 1)
            flagged = table[table["severity"] != "NORMAL"]
            st.dataframe(flagged) if len(flagged) else st.write("No outliers.")
            actual, r, severity = engine.recent_anomalies(model(), backend, series, window)
            st.write("**Recent points** (compared with what the model expected)")
            start = length - window + 1
            st.line_chart(frame({"Actual": actual, "Low": r["low"], "High": r["high"]}, start))
            st.dataframe(frame({"actual": actual, "expected": r["point"],
                                "severity": severity}, start))
        run(show)

with tune_tab:
    st.write("Trains a LoRA adapter for TimesFM 2.5 on one column, then compares it "
             "with the untrained model on the last values, which are held out. "
             "This needs much more memory and time than forecasting; "
             "a free host may run out. It does not use the sidebar model.")
    column = st.selectbox("Column to train on", names, key="tune_column")
    context_len = st.selectbox("Context length", [32, 64, 128], index=1)
    steps = st.slider("Training steps", 5, 100, 20)
    if st.button("Fine-tune"):
        try:
            get_model.clear()  # free memory first
            bar = st.progress(0.0)
            res = engine.finetune(targets[names.index(column)], horizon, context_len,
                                  steps, progress=bar.progress)
            before = np.abs(res["before"] - res["truth"]).mean()
            after = np.abs(res["after"] - res["truth"]).mean()
            a, b = st.columns(2)
            a.metric("Error before (MAE)", f"{before:.2f}")
            b.metric("Error after (MAE)", f"{after:.2f}", f"{after - before:.2f}",
                     delta_color="inverse")
            st.line_chart(pd.DataFrame({"Actual": res["truth"], "Before": res["before"],
                                        "After": res["after"]}))
            st.download_button("Download adapter", res["adapter"], "lora_adapter.zip",
                               on_click="ignore")
        except ValueError as e:
            st.error(str(e))
