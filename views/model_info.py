"""How good is the model, and what drives its predictions."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.app_common import GREY, MODELS, TEAL, load_metrics, show, style
from src.features import FRIENDLY_NAMES


@st.cache_data
def test_predictions() -> pd.DataFrame:
    return pd.read_csv(MODELS / "test_predictions.csv", parse_dates=["date"])


def table(results: dict) -> None:
    df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(df, hide_index=True, width="stretch")


def render() -> None:
    st.title("Model performance")
    rep = load_metrics()
    st.caption(f"{rep['model']} · {rep['rows']:,} daily records · {rep['households']} households · "
               f"trained {rep['trained_on']}")

    known = rep["test_2026"]["Forecast: typical weather + history"]
    new = rep["new_households_2026"]["Forecast: typical weather, profile only"]
    anomaly = rep["anomaly_2026"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Forecast error, known", f"{known['Monthly median error %']}%", border=True,
              help="Median error of monthly units in 2026, using typical weather and load shedding, "
                   "for homes with history")
    k2.metric("Forecast error, new", f"{new['Monthly median error %']}%", border=True,
              help="Same, for homes never seen in training (profile only)")
    k3.metric("Daily R²", rep["test_2026"][rep["model"]]["R2"], border=True,
              help="With actual weather")
    k4.metric("Faults caught", f"{anomaly['episodes_detected']} / {anomaly['episodes']}", border=True,
              help="Injected fault periods in 2026 flagged at least once")

    st.warning("The households are **simulated**, so these scores show the pipeline works but are "
               "optimistic compared with real meters. Retrain on real data before relying on them.",
               icon=":material/science:")

    t1, t2, t3 = st.tabs(["Comparison", "Diagnostics", "What drives usage"])
    with t1:
        st.markdown("**Test year 2026** (not used for training or model selection). "
                    "Rows without 'Forecast' use the actual 2026 weather and load shedding.")
        table(rep["test_2026"])
        st.markdown("**Brand-new households** (40 homes held out of training), 2026")
        table(rep["new_households_2026"])
        st.markdown("**Validation Jul–Dec 2025** (used to pick the algorithm)")
        table(rep["validation_2025H2"])
        st.markdown(f"**Anomaly detection, 2026:** precision {anomaly['precision']:.0%}, "
                    f"recall {anomaly['recall']:.0%} (day level). Recall by fault type: "
                    + ", ".join(f"{k.replace('_', ' ')} {v:.0%}" for k, v in anomaly["recall_by_type"].items()))

    with t2:
        preds = test_predictions()
        daily = preds.groupby("date")[["units_kwh", "predicted"]].mean().reset_index()
        fig = go.Figure()
        fig.add_scatter(x=daily["date"], y=daily["units_kwh"], name="Actual", line=dict(color=GREY))
        fig.add_scatter(x=daily["date"], y=daily["predicted"], name="Predicted", line=dict(color=TEAL))
        st.markdown("**Average home, per day, 2026**")
        show(style(fig, 340, hovermode="x unified"))
        left, right = st.columns(2)
        normal = preds[preds["is_anomaly"] == 0]
        sample = normal.sample(min(3000, len(normal)), random_state=0)
        with left:
            st.markdown("**Actual vs predicted (normal days)**")
            fig = px.scatter(sample, x="units_kwh", y="predicted_with_history", opacity=0.35,
                             color_discrete_sequence=[TEAL],
                             labels={"units_kwh": "Actual kWh", "predicted_with_history": "Predicted kWh"})
            top = float(sample["units_kwh"].quantile(0.995))
            fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=GREY, dash="dash"),
                            showlegend=False)
            show(style(fig, 380))
        with right:
            st.markdown("**Error distribution (normal days)**")
            err = np.clip(normal["predicted_with_history"] - normal["units_kwh"], -5, 5)
            fig = px.histogram(x=err, nbins=60, color_discrete_sequence=[TEAL],
                               labels={"x": "Predicted - actual (kWh)"})
            show(style(fig, 380, showlegend=False))

    with t3:
        imp = pd.read_csv(MODELS / "feature_importance.csv").head(12).iloc[::-1]
        imp["Feature"] = imp["feature"].map(lambda f: FRIENDLY_NAMES.get(f, f.replace("_", " ").capitalize()))
        fig = px.bar(imp, x="importance_kwh", y="Feature", orientation="h", color_discrete_sequence=[TEAL],
                     labels={"importance_kwh": "Rise in daily error when shuffled (kWh)"})
        show(style(fig, 440))
        st.caption("Permutation importance on the 2026 test data.")
