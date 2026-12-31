"""Forecasting, anomaly detection and summaries used by training and the app."""
import numpy as np
import pandas as pd

from .calendar_pk import add_calendar_flags
from .features import WEATHER_COLUMNS, build_features

BREAKDOWN = {
    "ac_kwh": "Air conditioners", "fans_coolers_kwh": "Fans & coolers",
    "fridge_freezer_kwh": "Fridge & freezer", "lighting_kwh": "Lighting",
    "water_pump_kwh": "Water pump", "other_kwh": "Other appliances",
}


# --------------------------------------------------------------------------- summaries
def monthly_summary(daily: pd.DataFrame) -> pd.DataFrame:
    agg = {"units_kwh": "sum", "temp_mean": "mean", "load_shedding_hours": "mean",
           "is_anomaly": "sum", **{c: "sum" for c in BREAKDOWN}}
    month = daily["date"].dt.to_period("M").dt.to_timestamp().rename("month")
    out = daily.groupby(["household_id", month]).agg(agg).reset_index()
    return out.rename(columns={"units_kwh": "units", "is_anomaly": "anomaly_days"})


def climatology(daily: pd.DataFrame) -> pd.DataFrame:
    """Typical weather per day of year (smoothed over +/- 7 days)."""
    wx = daily.drop_duplicates("date")
    by_day = wx.groupby(wx["date"].dt.dayofyear)[WEATHER_COLUMNS].mean().reindex(range(1, 367))
    by_day = by_day.interpolate(limit_direction="both")
    wrapped = pd.concat([by_day.iloc[-7:], by_day, by_day.iloc[:7]])
    return wrapped.rolling(15, center=True, min_periods=1).mean().iloc[7:-7].round(2)


def typical_load_shedding(daily: pd.DataFrame) -> dict:
    g = daily.groupby(["feeder_category", daily["date"].dt.month])["load_shedding_hours"].mean()
    return {(feeder, int(month)): round(float(v), 1) for (feeder, month), v in g.items()}


# --------------------------------------------------------------------------- prediction
def future_frame(profile: dict, month_start, clim: pd.DataFrame, load_shed_hours: float) -> pd.DataFrame:
    """One row per day of a month with typical weather, ready for the model."""
    start = pd.Timestamp(month_start).replace(day=1)
    dates = pd.date_range(start, start + pd.offsets.MonthEnd(0))
    df = pd.DataFrame({"date": dates})
    weather = clim.loc[dates.dayofyear, WEATHER_COLUMNS].reset_index(drop=True)
    df = pd.concat([df, weather], axis=1)
    df = add_calendar_flags(df)
    for key, value in profile.items():
        if key not in df.columns:
            df[key] = value
    df["load_shedding_hours"] = load_shed_hours
    return df


def predict_units(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    X = build_features(frame)[bundle["features"]]
    return np.clip(bundle["model"].predict(X), 0.2, None)


def predict_breakdown(bundle: dict, frame: pd.DataFrame, totals: np.ndarray) -> pd.DataFrame:
    """Appliance split, rescaled so that each day adds up to `totals`."""
    X = build_features(frame)[bundle["features"]]
    parts = pd.DataFrame({c: np.clip(m.predict(X), 0, None)
                          for c, m in bundle["breakdown_models"].items()})
    scale = totals / parts.sum(axis=1).replace(0, np.nan)
    return parts.mul(scale.fillna(0), axis=0)


# --------------------------------------------------------------------------- anomalies
def log_ratio(actual, expected) -> np.ndarray:
    return np.log((np.asarray(actual) + 0.5) / (np.asarray(expected) + 0.5))


def household_calibration(df: pd.DataFrame, predicted: np.ndarray) -> tuple[dict, dict]:
    """Per-household habit factor and normal day-to-day spread (robust to outliers)."""
    ratio = pd.Series(log_ratio(df["units_kwh"], predicted), index=df.index)
    grouped = ratio.groupby(df["household_id"])
    factor = np.exp(grouped.median())
    sigma = grouped.apply(lambda r: 1.4826 * (r - r.median()).abs().median()).clip(lower=0.05)
    return factor.to_dict(), sigma.to_dict()


def anomaly_scores(df: pd.DataFrame, expected: np.ndarray, sigma) -> pd.Series:
    """Robust z-score of the 3-day median of actual/expected, per household.

    `df` must be sorted by household and date.
    """
    ratio = pd.Series(log_ratio(df["units_kwh"], expected), index=df.index)
    smooth = ratio.groupby(df["household_id"]).transform(lambda r: r.rolling(3, min_periods=1).median())
    spread = df["household_id"].map(sigma) if isinstance(sigma, dict) else sigma
    return smooth / spread


def flag_anomalies(z: pd.Series, thresholds: dict) -> np.ndarray:
    return np.where(z > thresholds["high"], "high", np.where(z < -thresholds["low"], "low", ""))


def episodes(df: pd.DataFrame, flag_col: str = "flag") -> pd.DataFrame:
    """Group consecutive flagged days into episodes (df = one household, sorted)."""
    flagged = df[df[flag_col] != ""]
    if flagged.empty:
        return pd.DataFrame(columns=["Start", "End", "Days", "Type", "Actual", "Expected", "Extra units"])
    new_block = (flagged["date"].diff().dt.days.fillna(99) > 2) | (flagged[flag_col] != flagged[flag_col].shift())
    rows = []
    for _, block in flagged.groupby(new_block.cumsum()):
        rows.append({
            "Start": block["date"].iloc[0].date(), "End": block["date"].iloc[-1].date(),
            "Days": len(block),
            "Type": "Higher than normal" if block[flag_col].iloc[0] == "high" else "Lower than normal",
            "Actual": round(block["units_kwh"].sum(), 1), "Expected": round(block["expected"].sum(), 1),
            "Extra units": round(block["units_kwh"].sum() - block["expected"].sum(), 1),
        })
    return pd.DataFrame(rows)


def statistical_anomalies(series: pd.Series, window: int = 30, threshold: float = 3.0) -> pd.DataFrame:
    """For uploaded readings without a household profile: rolling median + MAD."""
    baseline = series.rolling(window, min_periods=max(5, window // 4), center=True).median()
    resid = np.log((series + 0.5) / (baseline + 0.5))
    sigma = max(1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid))), 0.08)
    z = resid / sigma
    return pd.DataFrame({"units": series, "typical": baseline, "z": z,
                         "flag": np.where(z > threshold, "high", np.where(z < -threshold, "low", ""))})
