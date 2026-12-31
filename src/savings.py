"""Energy-saving measures.

Savings are engineering estimates applied to the model's appliance split. They are
deliberately NOT raw ML "what-if" predictions: tree models can exaggerate the effect
of changing one input, while wattage arithmetic is transparent and checkable.
"""
import numpy as np
import pandas as pd

AC_INVERTER_KW, AC_STANDARD_KW = 0.90, 1.55
FAN_AC_W, FAN_DC_W, COOLER_W = 75, 35, 190


def applicable_measures(p: dict) -> dict:
    """{name: assumption} for measures that make sense for this household."""
    measures = {}
    n_ac = p["inverter_acs"] + p["non_inverter_acs"]
    if n_ac and p["ac_setpoint_c"] < 26:
        measures["Set AC to 26 °C"] = "About 6% less AC energy per degree raised"
    if n_ac and p["ac_hours_per_day"] >= 3:
        measures["Run AC 2 hours less per day"] = "AC energy scales with running hours"
    if p["non_inverter_acs"]:
        measures["Switch to inverter AC"] = "Inverter units draw ~0.9 kW vs ~1.55 kW"
    if p["dc_fans"] < p["ceiling_fans"]:
        measures["Fit DC inverter fans"] = f"{FAN_DC_W} W instead of {FAN_AC_W} W per fan"
    if p["deep_freezer"]:
        measures["Unplug the deep freezer"] = "~1.5 units/day, more in summer"
    elif p["refrigerators"] >= 2:
        measures["Use one refrigerator"] = "~1 unit/day, more in summer"
    if p["electric_geyser"]:
        measures["Gas / solar water heating"] = "~3 units on cold days removed"
    if p["water_pump"]:
        measures["Float switch on water pump"] = "Stops overflow running (~20% of pump use)"
    return measures


def measure_saving(name: str, p: dict, parts: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Units saved per day. `parts` = predicted appliance kWh, `frame` = weather days."""
    ac = parts["ac_kwh"].to_numpy()
    if name == "Set AC to 26 °C":
        return ac * (1 - 1 / (1 + 0.06 * (26 - p["ac_setpoint_c"])))
    if name == "Run AC 2 hours less per day":
        return ac * min(2 / p["ac_hours_per_day"], 1)
    if name == "Switch to inverter AC":
        std = p["non_inverter_acs"] * AC_STANDARD_KW
        share = std / (std + p["inverter_acs"] * AC_INVERTER_KW)
        return ac * share * (1 - AC_INVERTER_KW / AC_STANDARD_KW)
    if name == "Fit DC inverter fans":
        old = p["ceiling_fans"] - p["dc_fans"]
        watts = old * FAN_AC_W + p["dc_fans"] * FAN_DC_W + p["air_coolers"] * COOLER_W * 0.6
        return parts["fans_coolers_kwh"].to_numpy() * old * (FAN_AC_W - FAN_DC_W) / watts
    if name in ("Unplug the deep freezer", "Use one refrigerator"):
        total = 1.05 * p["refrigerators"] + 1.5 * p["deep_freezer"]
        removed = 1.5 if name == "Unplug the deep freezer" else 1.05
        return parts["fridge_freezer_kwh"].to_numpy() * removed / total
    if name == "Gas / solar water heating":
        geyser = 3.2 * np.clip((18 - frame["temp_min"].to_numpy()) / 8, 0, 1)
        return np.minimum(geyser, 0.85 * parts["other_kwh"].to_numpy())
    if name == "Float switch on water pump":
        return 0.2 * parts["water_pump_kwh"].to_numpy()
    return np.zeros(len(parts))
