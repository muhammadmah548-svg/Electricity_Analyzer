"""Analyze the user's own consumption: typed monthly units or an uploaded CSV."""
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis import statistical_anomalies
from src.app_common import (AMBER, BLUE, CATEGORY_LABEL, GREY, RED, TEAL, bill_options, cliff_message, rs,
                            show, style)
from src.tariff import category_for, compute_bill, price_history

SAMPLE_UNITS = [112, 98, 104, 168, 236, 291, 318, 302, 274, 248, 151, 107]


def sample_months() -> pd.DataFrame:
    months = pd.date_range("2025-12-01", periods=12, freq="MS")
    return pd.DataFrame({"Month": months.strftime("%b %Y"), "Units": SAMPLE_UNITS})


def template_csv() -> bytes:
    dates = pd.date_range("2026-09-01", periods=90, freq="D")
    rng = np.random.default_rng(1)
    units = np.round(9 + 1.5 * rng.standard_normal(90), 1)
    units[40:46] += 7  # example fault
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "units": units}).to_csv(index=False).encode()


def read_upload(file) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file.getvalue()))
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df or not ({"units", "reading"} & set(df.columns)):
        raise ValueError("The file needs a 'date' column and a 'units' or 'reading' column.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    value = "units" if "units" in df else "reading"
    df[value] = pd.to_numeric(df[value], errors="coerce")
    df = df.dropna(subset=["date", value]).sort_values("date").drop_duplicates("date")
    if value == "reading":            # cumulative meter readings -> units per period
        df["units"] = df["reading"].diff()
        df = df.dropna(subset=["units"])
    if (df["units"] < 0).any():
        raise ValueError("Negative usage found. Meter readings must only increase.")
    if len(df) < 2:
        raise ValueError("Please provide at least two rows with a valid date and number.")
    return df[["date", "units"]].reset_index(drop=True)


def monthly_report(months: pd.Series, units: list, load_kw: int, key: str) -> None:
    priced = price_history(units, load_kw, **bill_options())
    priced["month"] = months.to_numpy()
    n = len(units)
    latest = priced.iloc[-1]

    k1, k2 = st.columns(2)
    k3, k4 = st.columns(2)
    k1.metric(f"Units, last {min(n, 12)} months", f"{sum(units[-12:]):,.0f}", border=True)
    k2.metric("Cost at today's rates", rs(priced["bill_pkr"].iloc[-12:].sum()), border=True)
    k3.metric(f"Latest category ({latest['month']:%b %y})", CATEGORY_LABEL[latest["category"]], border=True)
    peak = priced.iloc[int(np.argmax(units))]
    k4.metric("Peak month", f"{peak['units']:,.0f}", f"{peak['month']:%b %Y}", delta_color="off",
              delta_arrow="off", border=True)
    if n < 6:
        st.caption("Fewer than 6 months given, so protected status is judged on the months available.")

    fig = go.Figure()
    fig.add_bar(x=priced["month"], y=priced["units"], name="Units",
                marker_color=[TEAL if c != "unprotected" else BLUE for c in priced["category"]])
    fig.add_scatter(x=priced["month"], y=priced["bill_pkr"], name="Bill (Rs)", yaxis="y2",
                    line=dict(color=AMBER, width=3))
    fig.add_hline(y=200, line_color=RED, line_dash="dash")
    if n <= 14:
        fig.update_xaxes(dtick="M1", tickformat="%b %y")
    show(style(fig, 380, yaxis=dict(title="kWh"),
               yaxis2=dict(title="Rs", overlaying="y", side="right", showgrid=False, rangemode="tozero")),
         key=f"{key}_chart")
    st.caption("Bars: green = protected rate, blue = unprotected rate.")

    # protected status outlook
    recent = [round(u) for u in units[-6:]]
    clean = 0
    for u in reversed(recent):
        if u > 200:
            break
        clean += 1
    if any(u > 200 for u in recent):
        st.info(f"Protected rates need 6 months in a row at 200 units or less. You have **{clean}** so far, "
                f"so **{6 - clean} more** low month(s) are needed.", icon=":material/shield:")
    else:
        st.success("All recent months are at 200 units or below, so protected rates apply.",
                   icon=":material/shield:")

    near = priced[(priced["units"] > 200) & (priced["units"] <= 240)]
    if len(near):
        trimmed = price_history([200 if 200 < u <= 240 else u for u in units], load_kw, **bill_options())
        saving = priced["bill_pkr"].iloc[-12:].sum() - trimmed["bill_pkr"].iloc[-12:].sum()
        if saving > 0:
            st.warning(f"You crossed 200 by a small margin in "
                       f"{', '.join(f'{d:%b %Y}' for d in near['month'])}. Staying at 200 in those months "
                       f"would have saved about **{rs(saving)}** over the last year.",
                       icon=":material/warning:")

    # next month estimate
    next_month = priced["month"].iloc[-1] + pd.offsets.MonthBegin(1)
    if n >= 12:
        base = units[-12]
        trend = 1.0
        if n >= 15:
            trend = float(np.clip(sum(units[-3:]) / max(sum(units[-15:-12]), 1), 0.7, 1.3))
        estimate, how = base * trend, "same month last year" + (" adjusted for your recent trend" if n >= 15 else "")
    else:
        estimate, how = float(np.mean(units[-3:])), "average of your last 3 months"
    category = category_for(estimate, units, load_kw)
    bill = compute_bill(estimate, category, load_kw, **bill_options())
    st.subheader(f"Next month ({next_month:%B %Y})")
    c1, c2, c3 = st.columns([1, 1, 1.35])
    c1.metric("Expected units", f"{estimate:,.0f}", help=f"Based on {how}", border=True)
    c2.metric("Expected bill", rs(bill["total"]), border=True)
    c3.metric("Category", CATEGORY_LABEL[bill["category"]], border=True)
    cliff_message(estimate, bill["category"], load_kw)

    st.download_button("Download this analysis (CSV)",
                       priced[["month", "units", "category", "bill_pkr"]].round(0).to_csv(index=False).encode(),
                       "my_bill_analysis.csv", "text/csv", icon=":material/download:", key=f"{key}_download")


def daily_report(df: pd.DataFrame, load_kw: int) -> None:
    series = df.set_index("date")["units"]
    result = statistical_anomalies(series)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Days of readings", len(df), border=True)
    k2.metric("Average per day", f"{series.mean():.1f} units", border=True)
    k3.metric("Highest day", f"{series.max():.1f} units", f"{series.idxmax():%d %b %Y}", delta_color="off",
              delta_arrow="off", border=True)
    k4.metric("Unusual days", int((result["flag"] != "").sum()), border=True)

    fig = go.Figure()
    fig.add_scatter(x=result.index, y=result["typical"], name="Your typical level", line=dict(color=GREY))
    fig.add_scatter(x=result.index, y=result["units"], name="Units", line=dict(color=TEAL))
    for flag, name, color in [("high", "Unusually high", RED), ("low", "Unusually low", AMBER)]:
        pts = result[result["flag"] == flag]
        fig.add_scatter(x=pts.index, y=pts["units"], mode="markers", name=name, marker=dict(color=color, size=8))
    show(style(fig, 360, hovermode="x unified"), key="readings_chart")
    st.caption("Anomalies compare each day with your own 30-day typical level (robust median method).")

    days = series.resample("MS").count()
    monthly = series.resample("MS").sum()
    complete = days >= days.index.days_in_month * 0.9
    st.subheader("Monthly view")
    if (~complete).any():
        st.caption("Partial months are shown as measured but left out of the bill analysis.")
        st.dataframe(pd.DataFrame({"Month": monthly.index.strftime("%b %Y"), "Units": monthly.round(0).values,
                                   "Days recorded": days.values}), hide_index=True, width="stretch")
    full = monthly[complete]
    if len(full):
        scaled = full / days[complete] * full.index.days_in_month
        monthly_report(pd.Series(full.index), scaled.round(1).tolist(), load_kw, key="daily")
    else:
        projected = series.mean() * 30
        st.info(f"No complete month yet. At your current rate you would use about "
                f"**{projected:,.0f} units** in 30 days.")


def render() -> None:
    st.title("Analyze my bills")
    st.caption("Use your own numbers. Your data stays in this session and is not saved to disk.")
    load_kw = st.number_input("Sanctioned load on your bill (kW)", 1, 4, 1)
    tab_type, tab_upload = st.tabs(["Type monthly units", "Upload a CSV"])

    with tab_type:
        st.markdown("Your bill prints a **12-month history**. Type those units here (oldest first). "
                    "The values shown are only an example.")
        left, right = st.columns([1, 3])
        with left:
            edited = st.data_editor(sample_months(), num_rows="dynamic", hide_index=True, key="typed", height=495,
                                    column_config={"Units": st.column_config.NumberColumn(min_value=0, step=1),
                                                   "Month": st.column_config.TextColumn(help="e.g. Jan 2026")})
        with right:
            table = edited.dropna().copy()
            table["date"] = pd.to_datetime(table["Month"], format="%b %Y", errors="coerce")
            bad = table["date"].isna().sum()
            table = table.dropna(subset=["date"]).sort_values("date")
            if bad:
                st.warning(f"{bad} row(s) skipped: write months like 'Jan 2026'.")
            if len(table):
                monthly_report(table["date"], table["Units"].astype(float).tolist(), load_kw, key="typed")
            else:
                st.info("Add at least one month.")

    with tab_upload:
        st.markdown("Upload **daily or monthly** data with columns `date` and `units` "
                    "(or `reading` for cumulative meter readings).")
        st.download_button("Download an example file", template_csv(), "readings_example.csv", "text/csv",
                           icon=":material/download:")
        file = st.file_uploader("CSV file", type="csv")
        if file is None:
            return
        try:
            df = read_upload(file)
        except Exception as exc:  # show a readable message for bad files
            st.error(f"Could not read the file: {exc}")
            return
        gap = df["date"].diff().dt.days.median()  # typical days between rows
        if gap <= 2:
            daily_report(df, load_kw)
        elif 25 <= gap <= 45:
            monthly_report(df["date"].dt.to_period("M").dt.to_timestamp(), df["units"].tolist(), load_kw,
                           key="upload")
        else:
            st.error(f"Rows are about {gap:.0f} days apart. Please upload daily or monthly data.")
