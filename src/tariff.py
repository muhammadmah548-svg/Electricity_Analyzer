"""Pakistan domestic electricity bill engine (NEPRA uniform tariff).

Rules implemented
* Protected: <= 200 units this month AND in each of the previous 6 months.
  Gets the benefit of one previous slab (progressive).
* Unprotected: EVERY unit is charged at the rate of the slab the total reaches.
* Lifeline: <= 100 units now and in each of the previous 12 months, load <= 1 kW.
* Fixed charge is per kW of sanctioned load.
* Time-of-Use (load >= 5 kW) is not modelled.

All rates live in config/tariff.json.
"""
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

TARIFF_PATH = Path(__file__).resolve().parents[1] / "config" / "tariff.json"


@lru_cache(maxsize=1)
def load_tariff() -> dict:
    return json.loads(TARIFF_PATH.read_text())


def category_for(units: float, previous: list, load_kw: float = 1) -> str:
    """Consumer category for a month, given earlier monthly units (oldest first)."""
    units = round(units)
    prev = [round(u) for u in previous]
    if load_kw <= 1 and units <= 100 and len(prev) >= 12 and max(prev[-12:]) <= 100:
        return "lifeline"
    if load_kw < 5 and units <= 200 and all(u <= 200 for u in prev[-6:]):
        return "protected"
    return "unprotected"


def _slab_for(units: float, slabs: list) -> dict:
    for slab in slabs:
        if slab["upto"] is None or units <= slab["upto"]:
            return slab
    return slabs[-1]


def compute_bill(units: float, category: str, load_kw: float = 1, *, qta=None, ffca=None,
                 include_duty: bool = True, non_filer: bool = False, meter_rent: float = 0.0,
                 tariff: dict | None = None, with_lines: bool = True) -> dict:
    """Return a line-by-line bill estimate in PKR."""
    t = tariff or load_tariff()
    units = max(int(round(units)), 0)
    if category == "protected" and units > 200:
        category = "unprotected"
    if category == "lifeline" and units > 100:
        category = "unprotected"
    qta = t["qta"] if qta is None else qta
    ffca = t["ffca"] if ffca is None else ffca
    if category == "lifeline":
        qta = ffca = 0.0

    slabs = t[category]
    slab = _slab_for(units, slabs)
    if category == "protected" and units > slabs[0]["upto"]:
        first = slabs[0]["upto"]
        energy = first * slabs[0]["rate"] + (units - first) * slabs[1]["rate"]
        working = f"{first} x {slabs[0]['rate']:.2f} + {units - first} x {slabs[1]['rate']:.2f}"
    else:
        energy = units * slab["rate"]
        working = f"{units} x {slab['rate']:.2f}"

    fixed = slab["fixed_per_kw"] * load_kw
    if category == "lifeline":
        energy = max(energy, t["lifeline_minimum_charge"])
    fc_rate = t["fc_surcharge"][category]
    fc = units * fc_rate
    qta_amt = units * qta
    ffca_amt = units * ffca
    duty = (energy + qta_amt + ffca_amt) * t["electricity_duty_pct"] / 100 if include_duty else 0.0
    taxable = energy + fixed + fc + qta_amt + ffca_amt + meter_rent + duty
    gst = taxable * t["gst_pct"] / 100
    total = taxable + gst
    income_tax = 0.0
    if non_filer and total >= t["income_tax_threshold"]:
        income_tax = total * t["income_tax_nonfiler_pct"] / 100
        total += income_tax

    summary = {
        "units": units, "category": category, "rate": slab["rate"], "energy": energy,
        "fixed": fixed, "total": total, "per_unit": total / units if units else 0.0,
    }
    if not with_lines:
        return summary

    lines = [
        ("Cost of electricity", working, energy),
        ("Fixed charge", f"{load_kw:g} kW x {slab['fixed_per_kw']}", fixed),
        ("FC surcharge", f"{units} x {fc_rate:.2f}", fc),
        ("Quarterly adjustment (QTA)", f"{units} x {qta:.4f}", qta_amt),
        ("Fuel cost adjustment (FFCA/FCA)", f"{units} x {ffca:.4f}", ffca_amt),
    ]
    if meter_rent:
        lines.append(("Meter rent", "as billed", meter_rent))
    if include_duty:
        lines.append(("Electricity duty", f"{t['electricity_duty_pct']}%", duty))
    lines.append(("GST", f"{t['gst_pct']:g}%", gst))
    if income_tax:
        lines.append(("Income tax (non-filer)", f"{t['income_tax_nonfiler_pct']}%", income_tax))

    summary["lines"] = pd.DataFrame(lines, columns=["Item", "Working", "PKR"])
    return summary


def price_history(monthly_units: list, load_kw: float = 1, **options) -> pd.DataFrame:
    """Price consecutive months (oldest first), tracking protected status.

    Months with less than 6 months of earlier data are judged on what is available.
    """
    rows = []
    for i, units in enumerate(monthly_units):
        category = category_for(units, list(monthly_units[:i]), load_kw)
        bill = compute_bill(units, category, load_kw, with_lines=False, **options)
        rows.append({"units": units, "category": bill["category"], "bill_pkr": bill["total"]})
    return pd.DataFrame(rows)
