"""Predict consumption for any household and plan savings."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis import BREAKDOWN
from src.app_common import (APPLIANCE_COLORS, CATEGORY_LABEL, RED, TEAL, bill_options, cliff_message,
                            forecast_months, load_bundle, next_month_start, rs, show, style)
from src.savings import applicable_measures, measure_saving
from src.tariff import compute_bill, price_history

FEEDERS = {"low-loss": "Low-loss (little or no load shedding)", "medium-loss": "Medium-loss (~6-10 h/day)",
           "high-loss": "High-loss (~12-18 h/day)"}

# Default example home (also the "Family home" preset).
DEFAULT_PROFILE = {
    "family_members": 6, "house_size_sqyd": 120, "rooms": 3, "income_group": "middle",
    "area_type": "urban", "ceiling_fans": 4, "dc_fans": 0, "inverter_acs": 0,
    "non_inverter_acs": 1, "air_coolers": 0, "ac_hours_per_day": 6.0, "ac_setpoint_c": 22,
    "refrigerators": 1, "led_bulbs": 8, "tv_count": 1, "deep_freezer": False,
    "water_pump": True, "washing_machine": True, "iron": True, "ups": True,
    "electric_geyser": False, "room_heater": False, "feeder_category": "medium-loss",
    "sanctioned_load_kw": 2, "load_shed_override": None,
}
WIDGET_KEYS = [k for k in DEFAULT_PROFILE if k != "load_shed_override"]

PRESETS = {
    "Small flat": {
        "family_members": 2, "house_size_sqyd": 60, "rooms": 2, "income_group": "low",
        "area_type": "rural", "ceiling_fans": 2, "dc_fans": 1, "inverter_acs": 1,
        "non_inverter_acs": 0, "air_coolers": 0, "ac_hours_per_day": 6.0, "ac_setpoint_c": 24,
        "refrigerators": 1, "led_bulbs": 4, "tv_count": 1, "deep_freezer": False,
        "water_pump": True, "washing_machine": False, "iron": False, "ups": False,
        "electric_geyser": False, "room_heater": False, "feeder_category": "low-loss",
        "sanctioned_load_kw": 1, "load_shed_override": None,
    },
    "Family home": dict(DEFAULT_PROFILE),
    "Large home": {
        "family_members": 8, "house_size_sqyd": 300, "rooms": 5, "income_group": "upper",
        "area_type": "urban", "ceiling_fans": 6, "dc_fans": 2, "inverter_acs": 1,
        "non_inverter_acs": 2, "air_coolers": 1, "ac_hours_per_day": 10.0, "ac_setpoint_c": 21,
        "refrigerators": 2, "led_bulbs": 12, "tv_count": 3, "deep_freezer": True,
        "water_pump": True, "washing_machine": True, "iron": True, "ups": True,
        "electric_geyser": True, "room_heater": False, "feeder_category": "medium-loss",
        "sanctioned_load_kw": 4, "load_shed_override": 10.0,
    },
}


def _apply_preset(values):
    """Button callback: fill every form widget with a preset, clear old prediction."""
    for key in WIDGET_KEYS:
        st.session_state[key] = values[key]
    override = values.get("load_shed_override")
    st.session_state["load_shed_toggle"] = override is not None
    st.session_state["load_shed_override_value"] = float(override if override is not None else 8.0)
    st.session_state.pop("predict_profile", None)
    st.session_state.pop("predict_warnings", None)


def normalize_profile(raw):
    """Return a clean profile dict plus a list of friendly warnings."""
    p = dict(raw)
    warnings = []
    if p["dc_fans"] > p["ceiling_fans"]:
        warnings.append("DC fans cannot exceed total fans — DC fan count was adjusted to match.")
        p["dc_fans"] = p["ceiling_fans"]
    has_ac = (p["inverter_acs"] + p["non_inverter_acs"]) > 0
    if not has_ac:
        p["ac_hours_per_day"] = 0.0
        p["ac_setpoint_c"] = 26
    appliance_count = (p["ceiling_fans"] + p["inverter_acs"] + p["non_inverter_acs"]
                       + p["air_coolers"] + p["refrigerators"] + p["tv_count"])
    if appliance_count == 0:
        warnings.append("This home has almost no appliances, so the prediction will be near zero. "
                        "Add fans, a fridge or an AC for a realistic estimate.")
    if p["rooms"] > 0 and p["family_members"] > 3 * p["rooms"]:
        warnings.append("More than 3 people per room usually means higher water-pump and lighting use — "
                        "the estimate follows the appliances you listed.")
    if has_ac and p["ac_setpoint_c"] <= 18:
        warnings.append("An AC setpoint of 18 °C or below uses a lot of extra electricity — "
                        "see the Ways to save tab.")
    if p["load_shed_override"] is not None and p["load_shed_override"] >= 16:
        warnings.append("Load shedding of 16+ hours/day is extreme — double-check this value.")
    return p, warnings


def _num(col, label, key, lo, hi, step=1):
    return col.number_input(label, lo, hi, value=DEFAULT_PROFILE[key], step=step, key=key)


def _choice(col, label, key, options, fmt=None):
    idx = list(options).index(DEFAULT_PROFILE[key]) if DEFAULT_PROFILE[key] in options else 0
    kw = {"index": idx, "key": key}
    if fmt is not None:
        kw["format_func"] = fmt
    return col.selectbox(label, options, **kw)


def profile_form() -> dict:
    p = {}
    with st.container(border=True):
        st.markdown("**Home**")
        c = st.columns(5)
        p["family_members"] = _num(c[0], "People", "family_members", 1, 20)
        p["house_size_sqyd"] = _choice(c[1], "House size (sq. yd)", "house_size_sqyd",
                                       [60, 80, 120, 200, 300, 500])
        p["rooms"] = _num(c[2], "Rooms", "rooms", 1, 10)
        p["income_group"] = _choice(c[3], "Income group", "income_group", ["low", "middle", "upper"])
        p["area_type"] = _choice(c[4], "Area", "area_type", ["urban", "semi-urban", "rural"])

        st.markdown("**Cooling**")
        c = st.columns(5)
        p["ceiling_fans"] = _num(c[0], "Fans (total)", "ceiling_fans", 0, 15)
        p["dc_fans"] = _num(c[1], "of which DC inverter", "dc_fans", 0, 15)
        p["inverter_acs"] = _num(c[2], "Inverter ACs", "inverter_acs", 0, 4)
        p["non_inverter_acs"] = _num(c[3], "Standard ACs", "non_inverter_acs", 0, 4)
        p["air_coolers"] = _num(c[4], "Air coolers", "air_coolers", 0, 4)
        has_ac = p["inverter_acs"] + p["non_inverter_acs"] > 0
        c = st.columns(2)
        hours = c[0].slider("AC hours on a hot day (per AC)", 1.0, 16.0,
                            value=DEFAULT_PROFILE["ac_hours_per_day"], step=0.5,
                            disabled=not has_ac, key="ac_hours_per_day")
        setpoint = c[1].slider("AC temperature setting (°C)", 16, 28,
                               value=DEFAULT_PROFILE["ac_setpoint_c"],
                               disabled=not has_ac, key="ac_setpoint_c")
        p["ac_hours_per_day"] = hours if has_ac else 0.0
        p["ac_setpoint_c"] = setpoint if has_ac else 26

        st.markdown("**Appliances**")
        c = st.columns(5)
        p["refrigerators"] = _num(c[0], "Refrigerators", "refrigerators", 0, 4)
        p["led_bulbs"] = _num(c[1], "LED bulbs", "led_bulbs", 0, 60)
        p["tv_count"] = _num(c[2], "TVs", "tv_count", 0, 6)
        c3, c4 = c[3], c[4]
        p["deep_freezer"] = int(c3.checkbox("Deep freezer", value=DEFAULT_PROFILE["deep_freezer"], key="deep_freezer"))
        p["water_pump"] = int(c3.checkbox("Water pump", value=DEFAULT_PROFILE["water_pump"], key="water_pump"))
        p["washing_machine"] = int(c3.checkbox("Washing machine", value=DEFAULT_PROFILE["washing_machine"],
                                                key="washing_machine"))
        p["iron"] = int(c4.checkbox("Electric iron", value=DEFAULT_PROFILE["iron"], key="iron"))
        p["ups"] = int(c4.checkbox("UPS / inverter battery", value=DEFAULT_PROFILE["ups"], key="ups"))
        p["electric_geyser"] = int(c4.checkbox("Electric geyser", value=DEFAULT_PROFILE["electric_geyser"],
                                                key="electric_geyser"))
        p["room_heater"] = int(c4.checkbox("Room heater", value=DEFAULT_PROFILE["room_heater"], key="room_heater"))

        st.markdown("**Connection**")
        c = st.columns(3)
        p["feeder_category"] = _choice(c[0], "Feeder", "feeder_category", list(FEEDERS), fmt=FEEDERS.get)
        p["sanctioned_load_kw"] = c[1].number_input(
            "Sanctioned load (kW)", 1, 4, value=DEFAULT_PROFILE["sanctioned_load_kw"], key="sanctioned_load_kw",
            help="Printed on your bill. 5 kW+ uses time-of-use billing, which is not modelled here.")
        own = c[2].toggle("Set load-shedding hours myself", key="load_shed_toggle")
        p["load_shed_override"] = (c[2].slider("Hours per day", 0.0, 20.0, 8.0, 0.5,
                                               key="load_shed_override_value") if own else None)
    return p


def price_path(units: list, load_kw: float) -> pd.DataFrame:
    """Price 6 lead-in months + 12 outlook months, return the outlook part."""
    return price_history(units, load_kw, **bill_options()).iloc[6:].reset_index(drop=True)


def _fail(title, err):
    """Friendly error panel with technical detail tucked away."""
    st.error(title)
    st.info("Your inputs were kept — fix the issue above and press **Predict bill** again. "
            "If this keeps happening, try the Family home preset at the top.")
    with st.expander("Technical details"):
        st.code(str(err))


def render() -> None:
    st.title("Predict & save")
    st.caption("Describe any home, press Predict bill, then see what would lower the cost.")

    # --- Example-home buttons -------------------------------------------------
    st.markdown("**Start with an example home:**")
    pc1, pc2, pc3, pc4 = st.columns(4)
    for col, name in zip([pc1, pc2, pc3], PRESETS):
        col.button(name, icon=":material/home:", width="stretch",
                   on_click=_apply_preset, args=(PRESETS[name],))
    pc4.button("Reset form", icon=":material/restart_alt:", width="stretch",
               on_click=_apply_preset, args=(DEFAULT_PROFILE,))

    live = profile_form()

    # --- Action bar ----------------------------------------------------------
    a1, a2 = st.columns([1, 2])
    clicked = a1.button("Predict bill", icon=":material/play_arrow:", type="primary", width="stretch")
    saved = st.session_state.get("predict_profile")
    if clicked:
        saved, warns = normalize_profile(live)
        st.session_state["predict_profile"] = saved
        st.session_state["predict_warnings"] = warns
    a2.caption("The prediction only updates when you press **Predict bill** — changing the form "
               "above does not silently recalculate.")

    if not saved:
        with st.container(border=True):
            st.markdown("### No prediction yet")
            s1, s2, s3 = st.columns(3)
            s1.markdown("**1. Describe the home**\nPick an example above or fill the form.")
            s2.markdown("**2. Press Predict bill**\nWe forecast the next 12 months of units and bills.")
            s3.markdown("**3. Check Ways to save**\nSee which change saves the most rupees.")
            st.caption("Tip: for figures from your own readings, use Analyze my bills instead.")
        return

    if normalize_profile(live)[0] != saved:
        st.info("You changed the form after the last prediction — press **Predict bill** to update the results below.")
    for w in st.session_state.get("predict_warnings", []):
        st.warning(w)

    # --- Load model (handled) ------------------------------------------------
    try:
        bundle = load_bundle()
        if "monthly_range" not in bundle or "profile" not in bundle["monthly_range"]:
            raise KeyError("monthly_range/profile missing from model bundle")
    except Exception as e:  # missing/corrupt bundle, version mismatch, retrain failure
        _fail("The prediction model could not be loaded.", e)
        return

    p = saved
    start = next_month_start()
    months = list(pd.date_range(start - pd.DateOffset(months=6), periods=18, freq="MS"))
    try:
        path = forecast_months(p, months)
        units = [float(u.sum()) for _, _, u, _ in path]
        if len(units) != 18 or not np.all(np.isfinite(units)) or any(u < 0 for u in units):
            raise ValueError(f"Forecast returned invalid units: {units}")
        bills = price_path(units, p["sanctioned_load_kw"])
        if bills.empty or "category" not in bills or "bill_pkr" not in bills:
            raise ValueError("Bill calculation returned an empty or incomplete result.")
    except Exception as e:
        _fail("The forecast could not be calculated for this home.", e)
        return
    outlook = months[6:]

    st.subheader("Prediction")
    target = st.select_slider("Month", options=outlook, format_func=lambda d: f"{d:%b %y}",
                              value=outlook[min(6, len(outlook) - 1)])
    i = outlook.index(target)
    u, category = units[6 + i], bills.loc[i, "category"]
    lo_r, hi_r = bundle["monthly_range"]["profile"]
    low, high = u * lo_r, u * hi_r
    try:
        bill = compute_bill(u, category, p["sanctioned_load_kw"], **bill_options())
    except Exception as e:
        _fail("The bill could not be calculated for the selected month.", e)
        return

    k1, k2, k3, k4 = st.columns([1, 1.15, 1.45, 1])
    k1.metric("Units", f"{u:,.0f}", border=True,
              help=f"Likely range {low:,.0f} - {high:,.0f}. Households differ in habits.")
    k2.metric("Bill", rs(bill["total"]), border=True)
    k3.metric("Category", CATEGORY_LABEL.get(bill["category"], bill["category"]), border=True,
              help="Based on the predicted units of the previous 6 months")
    k4.metric("Cost per unit", f"Rs {bill['per_unit']:.1f}", border=True)
    st.caption(f"Habits differ a lot between homes. In tests on homes the model had never seen, 80% of "
               f"months fell within a range like {low:,.0f}–{high:,.0f} units. "
               "Use *Analyze my bills* for figures from your own readings.")
    cliff_message(u, bill["category"], p["sanctioned_load_kw"])

    outlook_df = pd.DataFrame({
        "Month": [d.strftime("%Y-%m") for d in outlook],
        "Predicted units": [round(x) for x in units[6:]],
        "Category": bills["category"].values,
        "Estimated bill (Rs)": bills["bill_pkr"].round(0).values,
    })
    st.download_button("Download 12-month prediction (CSV)", outlook_df.to_csv(index=False).encode(),
                       "prediction_12_months.csv", "text/csv",
                       icon=":material/download:", width="stretch")

    tab_year, tab_split, tab_save = st.tabs(["12-month outlook", "Bill & appliances", "Ways to save"])
    with tab_year:
        fig = go.Figure()
        fig.add_bar(x=outlook, y=units[6:], name="Units", marker_color=TEAL,
                    customdata=np.stack([bills["bill_pkr"], bills["category"]], axis=1),
                    hovertemplate="%{x|%b %Y}<br>%{y:.0f} units<br>Rs %{customdata[0]:,.0f} "
                                  "(%{customdata[1]})<extra></extra>")
        fig.add_hline(y=200, line_color=RED, line_dash="dash", annotation_text="200-unit limit", annotation_position="top left")
        show(style(fig, 360))
        st.metric("Estimated cost, next 12 months", rs(bills["bill_pkr"].sum()),
                  f"{sum(units[6:]):,.0f} units", delta_color="off", delta_arrow="off")

    with tab_split:
        left, right = st.columns(2)
        parts = path[6 + i][3].sum()
        with left:
            st.markdown(f"**Appliance split, {target:%B %Y}**")
            fig = go.Figure(go.Pie(labels=list(BREAKDOWN.values()), values=[parts[c] for c in BREAKDOWN],
                                   hole=0.55, sort=False, marker_colors=APPLIANCE_COLORS))
            show(style(fig, 340))
        with right:
            st.markdown("**Bill, line by line**")
            st.dataframe(bill["lines"], hide_index=True, width="stretch",
                         column_config={"PKR": st.column_config.NumberColumn(format="%.0f")})

    with tab_save:
        try:
            measures = applicable_measures(p)
        except Exception as e:
            _fail("Saving measures could not be worked out for this home.", e)
            measures = {}
        if not measures:
            st.success("This home already uses the measures we check for.")
            return
        base_cost = bills["bill_pkr"].sum()
        rows, saved_daily, failed = [], {}, []
        for name, why in measures.items():
            try:
                saved = [measure_saving(name, p, parts, frame) for _, frame, _, parts in path]
                saved_daily[name] = saved
                reduced = [float(np.maximum(d - s, 0).sum()) for (_, _, d, _), s in zip(path, saved)]
                cost = price_path(reduced, p["sanctioned_load_kw"])["bill_pkr"].sum()
                rows.append({"Measure": name, "Units saved / year": sum(units[6:]) - sum(reduced[6:]),
                             "Rs saved / year": base_cost - cost, "Assumption": why})
            except Exception as e:
                failed.append(f"{name} ({e})")
        if failed:
            st.warning("Some measures were skipped because they failed: " + "; ".join(failed))
        if not rows:
            st.info("No saving measure could be calculated for this home.")
            return
        table = pd.DataFrame(rows).sort_values("Rs saved / year", ascending=False)

        chosen = st.multiselect("Combine measures", table["Measure"], default=table["Measure"].head(3))
        if not chosen:
            st.info("Select at least one measure above to see the combined saving.")
            combined = units[:]
        else:
            combined = []
            for idx, (_, _, daily, _) in enumerate(path):
                remaining = daily.copy()
                for name in chosen:   # apply one after another so savings are not counted twice
                    share = np.divide(saved_daily[name][idx], daily, out=np.zeros_like(daily), where=daily > 0)
                    remaining *= 1 - np.clip(share, 0, 1)
                combined.append(float(remaining.sum()))
        try:
            new_bills = price_path(combined, p["sanctioned_load_kw"])
        except Exception as e:
            _fail("The combined saving could not be priced.", e)
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Units saved per year", f"{sum(units[6:]) - sum(combined[6:]):,.0f}", border=True)
        c2.metric("Money saved per year", rs(base_cost - new_bills["bill_pkr"].sum()), border=True)
        protected_now = int((bills["category"] == "protected").sum())
        protected_new = int((new_bills["category"] == "protected").sum())
        c3.metric("Protected months", protected_new,
                  f"{protected_new - protected_now:+d}" if protected_new != protected_now else None,
                  border=True, help="Out of the next 12 months")
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Units saved / year": st.column_config.NumberColumn(format="%.0f"),
            "Rs saved / year": st.column_config.NumberColumn(format="%.0f"),
        })
        st.caption("Engineering estimates applied to the predicted appliance split. Equipment costs are not "
                   "included.")
