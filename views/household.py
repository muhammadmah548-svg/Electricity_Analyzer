"""Deep dive into one household: history, anomalies, appliances, forecast."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis import BREAKDOWN, episodes
from src.app_common import (AMBER, APPLIANCE_COLORS, BLUE, CATEGORY_LABEL, GREY, RED, TEAL, bill_options,
                            cliff_message, forecast_months, household_profile, household_scores,
                            load_bundle, load_households, monthly_with_bills, next_month_start, rs, show, style)
from src.tariff import category_for, compute_bill


def label(hid: str, households: pd.DataFrame) -> str:
    h = households.loc[hid]
    acs = h["inverter_acs"] + h["non_inverter_acs"]
    return f"{hid} · {h['income_group']} income · {h['family_members']} people · {acs} AC · {h['feeder_category']}"


def render() -> None:
    st.title("Household analyzer")
    households = load_households()

    # Quick demo buttons (set the picker value, then rerun)
    q1, q2, q3 = st.columns(3)
    if q1.button("SKR-001", width="stretch"):
        st.session_state["household_picker"] = "SKR-001"
        st.rerun()
    if q2.button("SKR-002", width="stretch"):
        st.session_state["household_picker"] = "SKR-002"
        st.rerun()
    if q3.button("SKR-044 (Fault Demo)", width="stretch"):
        st.session_state["household_picker"] = "SKR-044"
        st.rerun()

    hid = st.selectbox("Choose a household", households.index,
                       format_func=lambda x: label(x, households), key="household_picker")
    h = households.loc[hid]

    # Save button: the Dashboard will show only this household's dataset
    saved_hid = st.session_state.get("saved_household")
    b1, b2 = st.columns(2)
    if b1.button("Save to Dashboard", icon=":material/save:", width="stretch"):
        st.session_state["saved_household"] = hid
        st.success(f"Saved {hid} — open the Dashboard and it will show only this household's dataset.")
    if b2.button("Remove saved household", icon=":material/delete:", width="stretch",
                 disabled=not saved_hid):
        st.session_state["saved_household"] = None
        st.rerun()
    if saved_hid and saved_hid in households.index:
        st.info(f"Dashboard is currently filtered to saved household **{saved_hid}**.")

    st.markdown(" ".join(f":gray-badge[{text}]" for text in [
        f"{h['house_size_sqyd']} sq. yd · {h['rooms']} rooms", f"{h['ceiling_fans']} fans ({h['dc_fans']} DC)",
        f"{h['inverter_acs']} inverter + {h['non_inverter_acs']} standard AC", f"{h['refrigerators']} fridge",
        f"{h['air_coolers']} coolers", f"UPS: {'yes' if h['ups'] else 'no'}",
        f"Sanctioned load {h['sanctioned_load_kw']} kW"]))

    monthly = monthly_with_bills(bill_options())
    m = monthly[monthly["household_id"] == hid].reset_index(drop=True)
    last, year_ago = m.iloc[-1], m.iloc[-13]
    over = int((m["units"].iloc[-6:] > 200).sum())

    k1, k2, k3, k4 = st.columns([1, 1, 1.25, 1])
    k1.metric(f"Units, {last['month']:%b %Y}", f"{last['units']:,.0f}",
              f"{(last['units'] / year_ago['units'] - 1):+.0%} vs {year_ago['month']:%b %Y}",
              delta_color="inverse", border=True)
    k2.metric("Estimated bill", rs(last["bill_pkr"]), border=True, help="At current rates")
    k3.metric("Rate category", CATEGORY_LABEL[last["category"]], border=True,
              help=f"{over} of the last 6 months were above 200 units")
    k4.metric("Last 12 months", rs(m["bill_pkr"].iloc[-12:].sum()),
              f"{m['units'].iloc[-12:].sum():,.0f} units", delta_color="off", delta_arrow="off", border=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Monthly bills", "Daily use & anomalies", "Appliances", "Forecast"])

    with tab1:
        recent = m.iloc[-24:]
        fig = go.Figure()
        fig.add_bar(x=recent["month"], y=recent["units"], name="Units",
                    marker_color=[TEAL if c != "unprotected" else BLUE for c in recent["category"]])
        fig.add_hline(y=200, line_color=RED, line_dash="dash", annotation_text="200-unit limit", annotation_position="top left")
        fig.update_yaxes(title_text="kWh")
        show(style(fig, 340))
        st.caption("Green = protected rate, blue = unprotected rate.")
        table = recent[["month", "units", "category", "bill_pkr", "temp_mean", "load_shedding_hours"]].iloc[::-1]
        table = table.assign(category=table["category"].map(CATEGORY_LABEL))
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "month": st.column_config.DateColumn("Month", format="MMM YYYY"),
            "units": st.column_config.NumberColumn("Units", format="%.0f"),
            "category": "Category",
            "bill_pkr": st.column_config.NumberColumn("Bill (Rs)", format="%.0f"),
            "temp_mean": st.column_config.NumberColumn("Avg temp °C", format="%.1f"),
            "load_shedding_hours": st.column_config.NumberColumn("Load shedding h/day", format="%.1f"),
        })

    with tab2:
        scored = household_scores(hid)
        first, end = scored["date"].min().date(), scored["date"].max().date()
        default_start = (scored["date"].max() - pd.DateOffset(months=12)).date()
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        start, stop = c1.slider("Period", first, end, (default_start, end), format="DD MMM YY")
        truth = c2.toggle("Show injected faults", help="Ground truth hidden from the detector")
        view = scored[(scored["date"].dt.date >= start) & (scored["date"].dt.date <= stop)]

        fig = go.Figure()
        fig.add_scatter(x=view["date"], y=view["expected"], name="Expected (model)", line=dict(color=GREY))
        fig.add_scatter(x=view["date"], y=view["units_kwh"], name="Actual", line=dict(color=TEAL, width=1.5))
        for flag, name, color in [("high", "Unusually high", RED), ("low", "Unusually low", AMBER)]:
            pts = view[view["flag"] == flag]
            fig.add_scatter(x=pts["date"], y=pts["units_kwh"], mode="markers", name=name,
                            marker=dict(color=color, size=7))
        if truth:
            bad = view[view["is_anomaly"] == 1]
            fig.add_scatter(x=bad["date"], y=bad["units_kwh"], mode="markers", name="Injected fault",
                            marker=dict(symbol="circle-open", size=13, color="#7C3AED"))
        fig.update_yaxes(title_text="kWh per day")
        show(style(fig, 400, hovermode="x unified"))

        found = episodes(view)
        found = found[found["Days"] >= 3] if len(found) else found
        st.markdown(f"**{len(found)} unusual period(s)** of 3+ days in this window")
        if len(found):
            st.dataframe(found.iloc[::-1], hide_index=True, width="stretch")
            st.caption("Higher: check for AC gas leaks, a fridge that never stops, or a water pump left on. "
                       "Lower: an empty house, long outages, or a meter/reading problem.")

    with tab3:
        choices = list(m["month"].iloc[::-1])
        month = st.selectbox("Month", choices, format_func=lambda d: f"{d:%B %Y}")
        row = m[m["month"] == month].iloc[0]
        left, right = st.columns([2, 3])
        with left:
            fig = go.Figure(go.Pie(labels=list(BREAKDOWN.values()), values=[row[c] for c in BREAKDOWN],
                                   hole=0.55, sort=False, marker_colors=APPLIANCE_COLORS))
            show(style(fig, 360))
        with right:
            fig = go.Figure()
            recent = m.iloc[-12:]
            for (col, name), color in zip(BREAKDOWN.items(), APPLIANCE_COLORS):
                fig.add_bar(x=recent["month"], y=recent[col], name=name, marker_color=color)
            show(style(fig, 360, barmode="stack"))
        st.caption("Appliance split comes from simulated sub-meter data.")

    with tab4:
        months = list(pd.date_range(next_month_start(), periods=12, freq="MS"))
        target = st.selectbox("Forecast month", months, format_func=lambda d: f"{d:%B %Y}")
        bundle = load_bundle()
        profile = household_profile(hid)
        path = forecast_months(profile, months[: months.index(target) + 1], bundle["factors"].get(hid, 1.0))
        predicted = [units.sum() for _, _, units, _ in path]
        units = predicted[-1]
        low, high = (units * r for r in bundle["monthly_range"]["history"])
        history = m["units"].tolist() + predicted[:-1]
        category = category_for(units, history, profile["sanctioned_load_kw"])
        bill = compute_bill(units, category, profile["sanctioned_load_kw"], **bill_options())

        c1, c2, c3 = st.columns([1, 1, 1.3])
        c1.metric("Expected units", f"{units:,.0f}", border=True,
                  help=f"In testing, 80% of monthly forecasts were within a range like "
                       f"{low:,.0f} to {high:,.0f}")
        c2.metric("Expected bill", rs(bill["total"]), border=True)
        c3.metric("Rate category", CATEGORY_LABEL[bill["category"]], border=True)
        cliff_message(units, bill["category"], profile["sanctioned_load_kw"])
        st.dataframe(bill["lines"], hide_index=True, width="stretch",
                     column_config={"PKR": st.column_config.NumberColumn(format="%.0f")})
        st.caption("Uses typical weather for the month, typical load shedding for this feeder, and this "
                   "household's own usage habits.")
