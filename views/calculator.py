"""Line-by-line bill calculator and the protected/unprotected comparison."""
import plotly.graph_objects as go
import streamlit as st

from src.app_common import AMBER, BLUE, CATEGORY_LABEL, RED, TEAL, bill_options, rs, show, style
from src.tariff import compute_bill, load_tariff


def render() -> None:
    st.title("Bill calculator")
    c1, c2, c3 = st.columns(3)
    units = c1.number_input("Units this month", 0, 5000, 250, 1)
    load_kw = c2.number_input("Sanctioned load (kW)", 1, 4, 1)
    category = c3.selectbox("Consumer category", ["unprotected", "protected", "lifeline"],
                            format_func=CATEGORY_LABEL.get,
                            help="Protected: 200 units or less in each of the last 6 months (and this one).")
    if category == "protected" and units > 200:
        st.info("Above 200 units the month is billed as unprotected.")
    if category == "lifeline" and units > 100:
        st.info("Lifeline ends at 100 units, so this month is billed as unprotected.")

    opts = bill_options()
    bill = compute_bill(units, category, load_kw, **opts)
    left, right = st.columns([2, 3])
    with left:
        st.metric("Estimated total", rs(bill["total"]), border=True)
        st.metric("All-in cost per unit", f"Rs {bill['per_unit']:.2f}", border=True)
        st.dataframe(bill["lines"], hide_index=True, width="stretch",
                     column_config={"PKR": st.column_config.NumberColumn(format="%.2f")})
    with right:
        x = list(range(1, 701))
        unprotected = [compute_bill(u, "unprotected", load_kw, with_lines=False, **opts)["total"] for u in x]
        protected = [compute_bill(u, "protected", load_kw, with_lines=False, **opts)["total"] for u in x[:200]]
        fig = go.Figure()
        fig.add_scatter(x=x, y=unprotected, name="Unprotected", line=dict(color=BLUE, shape="hv"))
        fig.add_scatter(x=x[:200], y=protected, name="Protected", line=dict(color=TEAL, width=3))
        if units <= 700:
            fig.add_scatter(x=[units], y=[bill["total"]], name="Your bill", mode="markers",
                            marker=dict(size=13, color=AMBER))
        fig.add_vline(x=200.5, line_color=RED, line_dash="dash", annotation_text="200")
        fig.update_xaxes(title_text="Units")
        fig.update_yaxes(title_text="Bill (Rs)")
        show(style(fig, 440, hovermode="x unified"))
        st.caption("Unprotected bills jump at every slab because every unit is charged at the rate of the "
                   "slab reached.")

    t = load_tariff()
    with st.expander("Tariff table and sources"):
        for name in ["lifeline", "protected", "unprotected"]:
            rows, lower = [], 1
            for s in t[name]:
                rows.append({"Units": f"{lower}-{s['upto']}" if s["upto"] else f"{lower}+",
                             "Rs per unit": s["rate"], "Fixed Rs per kW": s["fixed_per_kw"]})
                lower = (s["upto"] or 0) + 1
            st.markdown(f"**{CATEGORY_LABEL[name]}**")
            st.dataframe(rows, hide_index=True, width="stretch")
        st.markdown(f"FC surcharge: Rs {t['fc_surcharge']['unprotected']} unprotected, "
                    f"Rs {t['fc_surcharge']['protected']} protected · GST {t['gst_pct']:g}%")
        st.markdown("Sources: " + " · ".join(f"[{i + 1}]({u})" for i, u in enumerate(t["sources"])))
        st.caption("Estimate only. Excludes arrears, late-payment surcharge and meter rent. "
                   "Time-of-use (5 kW+) is not modelled.")
