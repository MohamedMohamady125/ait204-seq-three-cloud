"""Streamlit UI for the three-cloud temperature forecaster.

No model code and no SQL here. Predictions go over HTTPS to the
FastAPI tier; Recent Predictions reads Supabase with the read-only
anon key (seq schema via the Accept-Profile header).
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
INPUT_HOURS, OUTPUT_HOURS = 72, 24


def _secret(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _secret("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _secret("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = _secret("SUPABASE_ANON_KEY")

st.set_page_config(page_title="Temperature Forecaster", page_icon="🌡️",
                   layout="wide")
st.title("Three-Cloud 24-Hour Temperature Forecaster")
st.caption("LSTM baseline vs. a hand-written self-attention model on the "
           "Jena Climate corpus. Every forecast is explained by its "
           "attention weights and logged for weekly review.")

(tab_concepts, tab_try, tab_compare, tab_recent,
 tab_failures, tab_card) = st.tabs(
    ["Concepts", "Try It", "Baseline vs. Attention", "Recent Predictions",
     "Failure Gallery", "Model Card"])


@st.cache_data(ttl=120)
def fetch_runs() -> list[dict]:
    try:
        return requests.get(f"{API_URL}/runs", timeout=30).json()
    except requests.RequestException:
        return []


def latest_run(runs: list[dict], model_type: str) -> dict | None:
    for r in runs:
        if r["model_type"] == model_type:
            return r
    return None


def attention_heatmap(matrix, title: str):
    arr = np.asarray(matrix)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    fig, ax = plt.subplots(figsize=(9, 4.5 if arr.shape[0] > 1 else 1.8))
    im = ax.imshow(arr, aspect="auto", cmap="viridis")
    ax.set(title=title, xlabel="input hour (0 = oldest of the 72)")
    if arr.shape[0] > 1:
        ax.set_ylabel("query hour")
    else:
        ax.set_yticks([])
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    return fig


def forecast_chart(window, target, predicted, pred_label="forecast"):
    plot = pd.DataFrame({
        "temperature (degC)": list(window) + list(target),
        "series": ["input"] * len(window)
        + ["actual next 24h"] * len(target),
    })
    plot["hour"] = range(len(plot))
    pred = pd.DataFrame({
        "temperature (degC)": list(predicted),
        "series": [pred_label] * len(predicted),
        "hour": range(len(window), len(window) + len(predicted)),
    })
    return pd.concat([plot, pred])


# ---------------------------------------------------------------- Concepts
with tab_concepts:
    st.header("Recurrence vs. attention")

    st.subheader("Scaled dot-product attention, derived")
    st.markdown(
        "Each hour of the input window is embedded as a vector. From "
        "every embedding $x_i$ we compute a query, key, and value:")
    st.latex(r"q_i = W_Q x_i, \qquad k_i = W_K x_i, \qquad v_i = W_V x_i")
    st.markdown(
        "The attention score between hour $i$ and hour $j$ is the dot "
        "product of query and key, scaled by the embedding width so the "
        "softmax does not saturate as dimensions grow:")
    st.latex(r"""
        A_{ij} \;=\; \mathrm{softmax}_j\!\left(
        \frac{q_i \cdot k_j}{\sqrt{d}}\right)
    """)
    st.markdown("Each hour's new representation is the attention-weighted "
                "mix of every hour's value vector:")
    st.latex(r"z_i \;=\; \sum_{j=1}^{72} A_{ij}\, v_j")
    st.markdown(
        "The matrix $A$ is exactly what the Try It tab renders: row $i$ "
        "shows which input hours hour $i$ consulted. Because the model "
        "has no notion of order by itself, a sinusoidal positional "
        "encoding is added to the embeddings first. Our block is written "
        "by hand (queries, keys, values, softmax) rather than imported "
        "from torch.nn.MultiheadAttention.")

    st.subheader("One step, side by side")
    st.table(pd.DataFrame({
        "Recurrent step (LSTM)": [
            "h_t = f(x_t, h_{t-1})",
            "Sequential: hour 72 waits for 71 steps",
            "Path from hour 1 to the forecast: 72 steps",
            "Memory squeezed through one hidden state",
            "No built-in explanation",
        ],
        "Self-attention step": [
            "z_i = sum_j A_ij v_j",
            "Parallel: all 72 hours at once",
            "Path from any hour to any hour: 1 step",
            "Every hour can read every other hour",
            "A_ij is the explanation",
        ],
    }, index=["update rule", "computation", "gradient path",
              "information flow", "interpretability"]))


# ------------------------------------------------------------------ Try It
with tab_try:
    st.header("Forecast the next 24 hours")
    st.markdown("Provide the last 72 hourly temperatures in degrees "
                "Celsius, oldest first. Load a real example from the "
                "held-out test set, or paste your own.")

    runs_rows = fetch_runs()
    attn_run = latest_run(runs_rows, "attention")
    examples = (attn_run or {}).get("examples", {}).get("illustrative", [])

    if examples:
        pick = st.selectbox(
            "Load a test-set example",
            options=range(len(examples)),
            format_func=lambda i: f"window starting "
                                  f"{examples[i]['start_ts'][:13]}h "
                                  f"(model MAE {examples[i]['mae']} C)")
        if st.button("Use this example"):
            st.session_state["window_text"] = ", ".join(
                str(v) for v in examples[pick]["window"])

    window_text = st.text_area(
        "72 comma-separated temperatures",
        value=st.session_state.get("window_text", ""),
        height=100)

    if st.button("Forecast", type="primary") and window_text.strip():
        try:
            window = [float(v) for v in window_text.replace("\n", ",")
                      .split(",") if v.strip()]
        except ValueError:
            st.error("Could not parse the input. Use numbers separated "
                     "by commas.")
            window = []
        if window:
            try:
                resp = requests.post(f"{API_URL}/predict",
                                     json={"window": window}, timeout=60)
            except requests.RequestException:
                st.error("Could not reach the model API. Try again in a "
                         "few seconds.")
                resp = None
            if resp is not None:
                if resp.status_code != 200:
                    st.error(f"API error {resp.status_code}: "
                             f"{resp.text[:300]}")
                else:
                    st.session_state["last_forecast"] = resp.json()
                    st.session_state["last_window"] = window

    result = st.session_state.get("last_forecast")
    if result:
        window = st.session_state["last_window"]
        st.success(f"Forecast ready (served by run "
                   f"`{result['served_by_run_id'][:8]}…`, "
                   f"{result['model_type']} model). Logged to the audit "
                   "trail with its attention vector.")

        chart = pd.DataFrame({
            "temperature (degC)": window + result["forecast"],
            "series": ["observed input"] * len(window)
            + ["forecast"] * len(result["forecast"]),
        })
        chart["hour"] = range(len(chart))
        st.line_chart(chart, x="hour", y="temperature (degC)",
                      color="series")

        st.subheader("Which past hours drove the forecast")
        st.pyplot(attention_heatmap(
            result["attention_mean"],
            "mean attention over the 72 input hours"))
        with st.expander("Full 72x72 attention matrix"):
            st.pyplot(attention_heatmap(result["attention"],
                                        "self-attention matrix A"))


# ------------------------------------------------- Baseline vs. Attention
with tab_compare:
    st.header("Baseline vs. attention")
    runs_rows = fetch_runs()
    if not runs_rows:
        st.warning("Could not load runs from the API right now.")
    else:
        table = pd.DataFrame([{
            "model": r["model_type"],
            "test MAE (degC)": r["headline_metric"],
            "test RMSE (degC)": (r.get("metrics") or {}).get("test_rmse"),
            "epochs": (r.get("hyperparameters") or {}).get("epochs"),
            "lr": (r.get("hyperparameters") or {}).get("lr"),
            "run id": r["id"][:8] + "…",
        } for r in runs_rows])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption("Metrics live in the Supabase runs table; the README "
                   "comparison table is generated from it by SQL.")

        attn_run = latest_run(runs_rows, "attention")
        examples = (attn_run or {}).get("examples", {}).get(
            "illustrative", [])
        if examples:
            st.subheader("Three illustrative inputs (from runs)")
            for e in examples:
                st.markdown(f"**Window starting {e['start_ts'][:13]}h**, "
                            f"attention-model MAE {e['mae']} C")
                st.line_chart(
                    forecast_chart(e["window"], e["target"],
                                   e["predicted"]),
                    x="hour", y="temperature (degC)", color="series")


# ------------------------------------------------------ Recent Predictions
with tab_recent:
    st.header("Recent predictions (audit trail)")
    st.markdown("Live from Supabase with the read-only anon key. Click "
                "a column header to sort; pick a row to see its "
                "attention heatmap.")

    if not (SUPABASE_URL and SUPABASE_ANON_KEY):
        st.warning("Supabase credentials are not configured for the UI.")
    else:
        try:
            resp = requests.get(
                f"{SUPABASE_URL}/rest/v1/predictions",
                params={"select": "id,created_at,input_hash,"
                                  "predicted_value_or_label,"
                                  "attention_vector_json,served_by_run_id",
                        "order": "created_at.desc", "limit": "100"},
                headers={"apikey": SUPABASE_ANON_KEY,
                         "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
                         "Accept-Profile": "seq"},
                timeout=30)
            rows = resp.json() if resp.status_code == 200 else []
        except requests.RequestException:
            rows = []

        if not rows:
            st.info("No predictions yet. Be the first: use the Try It "
                    "tab.")
        else:
            table = pd.DataFrame([{
                "when (UTC)": r["created_at"][:19].replace("T", " "),
                "first hour (degC)": r["predicted_value_or_label"][0],
                "last hour (degC)": r["predicted_value_or_label"][-1],
                "input hash": r["input_hash"][:12] + "…",
                "run": r["served_by_run_id"][:8] + "…",
            } for r in rows])
            st.dataframe(table, use_container_width=True, hide_index=True)

            picked = st.selectbox(
                "Attention drilldown",
                options=range(len(rows)),
                format_func=lambda i: f"{table.iloc[i]['when (UTC)']} "
                                      f"({table.iloc[i]['input hash']})")
            st.pyplot(attention_heatmap(
                rows[picked]["attention_vector_json"],
                "stored mean attention for this prediction"))


# ---------------------------------------------------------- Failure Gallery
with tab_failures:
    st.header("Where the attention model is confidently wrong")
    runs_rows = fetch_runs()
    attn_run = latest_run(runs_rows, "attention")
    failures = (attn_run or {}).get("examples", {}).get("failures", [])
    if not failures:
        st.info("Failure examples not loaded yet.")
    else:
        st.markdown(
            "The three held-out windows with the largest 24-hour MAE. "
            "The pattern across them: each contains a fast weather "
            "transition, a front arriving inside the forecast horizon. "
            "The model extrapolates the recent trend confidently, and "
            "the atmosphere changes regime instead. Nothing in the last "
            "72 hours announces the change, so attention has nothing "
            "useful to attend to: a limit of the input, not a bug in "
            "the architecture. This is why the product needs confidence "
            "intervals and a climatology fallback before anyone plans "
            "an event on it.")
        for e in failures:
            st.markdown(f"**Window starting {e['start_ts'][:13]}h**, "
                        f"MAE {e['mae']} C")
            st.line_chart(
                forecast_chart(e["window"], e["target"], e["predicted"],
                               pred_label="confident forecast"),
                x="hour", y="temperature (degC)", color="series")


# -------------------------------------------------------------- Model Card
with tab_card:
    card = ROOT / "model_card.md"
    if card.exists():
        st.markdown(card.read_text())
    else:
        st.info("model_card.md not found.")
