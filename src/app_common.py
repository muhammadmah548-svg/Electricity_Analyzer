"""Cached loaders, tariff settings and chart helpers for the Streamlit app."""
import importlib
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from .analysis import (anomaly_scores, flag_anomalies, future_frame, monthly_summary,
                       predict_breakdown, predict_units)
from .features import PROFILE_COLUMNS
from .tariff import load_tariff, price_history

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"


def _import_root_module(name):
    """Import a top-level project script (train_model/generate_data) by file location."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module(name)

TEAL, AMBER, RED, BLUE, GREY = "#0F766E", "#F59E0B", "#DC2626", "#2563EB", "#94A3B8"
APPLIANCE_COLORS = ["#2563EB", "#06B6D4", "#10B981", "#FACC15", "#8B5CF6", "#94A3B8"]
CATEGORY_LABEL = {"protected": "Protected", "unprotected": "Unprotected", "lifeline": "Lifeline"}


# --------------------------------------------------------------------------- loading
@st.cache_data(show_spinner="Loading dataset ...")
def load_data() -> pd.DataFrame:
    csv_path = DATA / "electricity_consumption.csv"
    gz_path = DATA / "electricity_consumption.csv.gz"
    if gz_path.exists():
        path = gz_path
    elif csv_path.exists():
        path = csv_path
    else:
        _import_root_module("generate_data").main()
        path = csv_path
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["household_id", "date"]).reset_index(drop=True)


@st.cache_data
def load_households() -> pd.DataFrame:
    load_data()
    return pd.read_csv(DATA / "households.csv").set_index("household_id")


@st.cache_resource(show_spinner="Loading model ...")
def load_bundle() -> dict:
    try:
        bundle = joblib.load(MODELS / "model_bundle.joblib")
        if bundle["sklearn_version"].split(".")[:2] != sklearn.__version__.split(".")[:2]:
            raise RuntimeError("model was saved with a different scikit-learn version")
        return bundle
    except Exception:  # missing file or different scikit-learn version
        load_data()
        with st.spinner("Training the model for this computer (about 5 minutes, first run only) ..."):
            return _import_root_module("train_model").main()


def load_metrics() -> dict:
    load_bundle()
    return json.loads((MODELS / "metrics.json").read_text())


# --------------------------------------------------------------------------- tariff settings
def sidebar_settings() -> None:
    t = load_tariff()
    with st.sidebar.expander("Tariff settings", icon=":material/tune:"):
        st.number_input("Quarterly adjustment (Rs/unit)", value=float(t["qta"]), step=0.1,
                        format="%.4f", key="qta")
        st.number_input("Fuel cost adjustment (Rs/unit)", value=float(t["ffca"]), step=0.1,
                        format="%.4f", key="ffca")
        st.checkbox("Electricity duty 1.5%", value=True, key="include_duty",
                    help="Some company bills no longer show it. Untick if yours doesn't.")
        st.checkbox("Not on FBR Active Taxpayers List", key="non_filer",
                    help="7.5% income tax on bills of Rs 25,000 or more.")
    st.sidebar.caption(f"Tariff: {t['name']}, checked {t['as_of']}. {t['next_review']}")


def bill_options() -> dict:
    t = load_tariff()
    return {
        "qta": st.session_state.get("qta", t["qta"]),
        "ffca": st.session_state.get("ffca", t["ffca"]),
        "include_duty": st.session_state.get("include_duty", True),
        "non_filer": st.session_state.get("non_filer", False),
    }


# --------------------------------------------------------------------------- derived tables
@st.cache_data(show_spinner="Pricing monthly bills ...")
def monthly_with_bills(options: dict) -> pd.DataFrame:
    monthly = monthly_summary(load_data())
    households = load_households()
    parts = []
    for hid, group in monthly.groupby("household_id"):
        priced = price_history(group["units"].tolist(), households.loc[hid, "sanctioned_load_kw"], **options)
        parts.append(group.assign(category=priced["category"].to_numpy(), bill_pkr=priced["bill_pkr"].to_numpy()))
    return pd.concat(parts, ignore_index=True)


@st.cache_data
def household_scores(household_id: str) -> pd.DataFrame:
    """Daily actual vs expected (personalised) with anomaly flags."""
    daily = load_data()
    hdf = daily[daily["household_id"] == household_id].reset_index(drop=True)
    bundle = load_bundle()
    expected = predict_units(bundle, hdf) * bundle["factors"].get(household_id, 1.0)
    z = anomaly_scores(hdf, expected, bundle["sigmas"].get(household_id, 0.15))
    hdf["expected"] = expected
    hdf["flag"] = flag_anomalies(z, bundle["thresholds"])
    return hdf


def household_profile(household_id: str) -> dict:
    row = load_households().loc[household_id]
    cols = PROFILE_COLUMNS + ["income_group", "area_type", "feeder_category", "sanctioned_load_kw"]
    return {c: row[c] for c in cols}


def forecast_months(profile: dict, months: list, factor: float = 1.0) -> list:
    """[(month_start, daily_frame, daily_units, appliance_split)] using typical weather."""
    bundle = load_bundle()
    out = []
    for month in months:
        shed = profile.get("load_shed_override")
        if shed is None:
            shed = bundle["load_shedding"].get((profile["feeder_category"], month.month), 0.0)
        frame = future_frame(profile, month, bundle["climatology"], shed)
        units = predict_units(bundle, frame) * factor
        out.append((month, frame, units, predict_breakdown(bundle, frame, units)))
    return out


def next_month_start() -> pd.Timestamp:
    return (pd.Timestamp(load_bundle()["data_end"]) + pd.offsets.MonthBegin(1)).normalize()


# --------------------------------------------------------------------------- presentation
def rs(value: float) -> str:
    return f"Rs {value:,.0f}"


def style(fig, height: int = 360, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), **layout)
    return fig


def show(fig, **kwargs) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, **kwargs)


def cliff_message(units: float, category: str, load_kw: float) -> None:
    """Warn about the 201-unit jump that removes protected status."""
    from .tariff import compute_bill

    opts = bill_options()
    if category == "protected" and 170 <= units <= 200:
        extra = (compute_bill(201, "unprotected", load_kw, **opts)["total"]
                 - compute_bill(200, "protected", load_kw, **opts)["total"])
        st.warning(f"**Close to the 200-unit limit.** Going just 1 unit over would cost about "
                   f"**{rs(extra)} more** this month and remove protected rates for 6 months.",
                   icon=":material/warning:")
    elif category == "unprotected" and 200 < units <= 240:
        saving = (compute_bill(units, "unprotected", load_kw, **opts)["total"]
                  - compute_bill(200, "protected", load_kw, **opts)["total"])
        st.info(f"Only **{units - 200:.0f} units above 200**. Staying at 200 or below for 6 months "
                f"would bring protected rates back (up to about {rs(saving)} less on a month like this).",
                icon=":material/lightbulb:")
