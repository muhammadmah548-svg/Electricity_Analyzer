"""Portfolio overview of all households."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.analysis import BREAKDOWN
from src.app_common import (AMBER, APPLIANCE_COLORS, TEAL, bill_options, load_data, load_households,
                            monthly_with_bills, rs, show, style)


def render() -> None:
    st.title("⚡ Electricity Consumption Analyzer")
    st.caption("200 simulated households in Sukkur (SEPCO area) · Jan 2024 – Nov 2026 · real Sukkur weather · "
               "bills re-priced at the current NEPRA tariff")

    households = load_households()
    monthly = monthly_with_bills(bill_options()).join(households, on="household_id")

    # If a household was saved on the Household Analyzer page ("Save to Dashboard"),
    # the whole dashboard (metrics, charts and dataset table) is filtered to it.
    saved_hid = st.session_state.get("saved_household")
    if saved_hid and saved_hid not in households.index:
        saved_hid = None
        st.session_state["saved_household"] = None
    if saved_hid:
        monthly = monthly[monthly["household_id"] == saved_hid]
        sh = households.loc[saved_hid]
        acs = sh["inverter_acs"] + sh["non_inverter_acs"]
        bc1, bc2 = st.columns([3, 1])
        bc1.info(f"Saved household from Household Analyzer: **{saved_hid}** · {sh['income_group']} income · "
                 f"{sh['family_members']} people · {acs} AC · {sh['feeder_category']} — "
                 "Dashboard is showing only this household's dataset.")
        if bc2.button("Show all households", icon=":material/restart_alt:", width="stretch"):
            st.session_state["saved_household"] = None
            st.rerun()

    f1, f2, f3, f4 = st.columns(4)
    years = f1.multiselect("Year", sorted(monthly["month"].dt.year.unique()), placeholder="All years")
    incomes = f2.multiselect("Income group", ["low", "middle", "upper"], placeholder="All groups")
    feeders = f3.multiselect("Feeder (load shedding)", ["low-loss", "medium-loss", "high-loss"],
                             placeholder="All feeders")
    ac = f4.selectbox("Air conditioning", ["All homes", "With AC", "Without AC"])

    has_ac = (monthly["inverter_acs"] + monthly["non_inverter_acs"]) > 0
    keep = has_ac.notna()
    if years:
        keep &= monthly["month"].dt.year.isin(years)
    if incomes:
        keep &= monthly["income_group"].isin(incomes)
    if feeders:
        keep &= monthly["feeder_category"].isin(feeders)
    if ac != "All homes":
        keep &= has_ac == (ac == "With AC")
    m = monthly[keep]
    if m.empty:
        st.info("No households match these filters.")
        return

    latest = m[m["month"] == m["month"].max()]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Households", m["household_id"].nunique(), border=True)
    k2.metric("Avg units / month", f"{m['units'].mean():,.0f}", border=True)
    k3.metric("Avg monthly bill", rs(m["bill_pkr"].mean()), border=True, help="At current rates")
    k4.metric("On protected rates", f"{(latest['category'] == 'protected').mean():.0%}", border=True,
              help=f"Share of households in {latest['month'].iloc[0]:%b %Y}")
    k5.metric("Anomaly days", f"{int(m['anomaly_days'].sum()):,}", border=True,
              help="Labelled faults in the simulated data")

    trend = m.groupby("month").agg(units=("units", "mean"), temp=("temp_mean", "mean"),
                                   shed=("load_shedding_hours", "mean")).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=trend["month"], y=trend["units"], name="Units per household", marker_color=TEAL)
    fig.add_trace(go.Scatter(x=trend["month"], y=trend["temp"], name="Avg temperature (°C)",
                             line=dict(color=AMBER, width=3)), secondary_y=True)
    fig.update_yaxes(title_text="kWh / month", secondary_y=False)
    fig.update_yaxes(title_text="°C", secondary_y=True, showgrid=False)
    st.subheader("Monthly consumption follows the heat")
    show(style(fig, 380))

    left, right = st.columns([2, 3])
    with left:
        st.subheader("Where the units go")
        split = m[list(BREAKDOWN)].sum()
        fig = go.Figure(go.Pie(labels=list(BREAKDOWN.values()), values=split.values, hole=0.55, sort=False,
                               marker_colors=APPLIANCE_COLORS))
        show(style(fig, 360, showlegend=True))
    with right:
        st.subheader("Average monthly units by group")
        grouped = m.groupby(["income_group", "feeder_category"])["units"].mean().reset_index()
        fig = px.bar(grouped, x="income_group", y="units", color="feeder_category", barmode="group",
                     category_orders={"income_group": ["low", "middle", "upper"],
                                      "feeder_category": ["low-loss", "medium-loss", "high-loss"]},
                     color_discrete_sequence=[TEAL, AMBER, "#B91C1C"],
                     labels={"income_group": "Income group", "units": "kWh / month", "feeder_category": "Feeder"})
        show(style(fig, 360))

    left, right = st.columns(2)
    with left:
        st.subheader("The 200-unit cliff")
        fig = px.histogram(m[m["units"] <= 800], x="units", nbins=80, color_discrete_sequence=[TEAL],
                           labels={"units": "Units in a month"})
        fig.add_vline(x=200.5, line_color="#DC2626", line_dash="dash", annotation_text="200 units")
        fig.update_yaxes(title_text="Household-months")
        show(style(fig, 340))
        near = ((m["units"] > 200) & (m["units"] <= 230)).mean()
        st.caption(f"{near:.0%} of household-months land just above the line (201-230 units), "
                   "where a small saving matters most.")
    with right:
        st.subheader("Season heatmap (units per household)")
        heat = m.assign(year=m["month"].dt.year, mon=m["month"].dt.month).pivot_table(
            index="year", columns="mon", values="units", aggfunc="mean")
        names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig = px.imshow(heat.values, x=[names[i - 1] for i in heat.columns], y=[str(y) for y in heat.index],
                        color_continuous_scale="YlOrRd", aspect="auto", text_auto=".0f")
        fig.update_coloraxes(showscale=False)
        fig.update_yaxes(type="category")
        show(style(fig, 340))

    with st.expander("Browse the dataset"):
        daily = load_data()
        if saved_hid:
            daily = daily[daily["household_id"] == saved_hid]
        st.dataframe(daily.head(1000), width="stretch", hide_index=True)
        if saved_hid:
            st.caption(f"Saved household {saved_hid} · showing first 1,000 of {len(daily):,} rows "
                       "from data/electricity_consumption.csv")
        else:
            st.caption(f"First 1,000 of {len(daily):,} rows. Full file: data/electricity_consumption.csv")
        st.download_button("Download monthly summary (CSV)", m.to_csv(index=False).encode(),
                           "monthly_summary.csv", "text/csv", icon=":material/download:")
