"""Generate the Electricity Consumption Analyzer dataset.

Daily electricity use of 200 households in Sukkur (SEPCO area), Jan 2024 - Nov 2026.

* Weather is REAL: Open-Meteo historical archive for Sukkur (CC BY 4.0).
* Households and meter readings are SIMULATED from appliance wattage, weather,
  load shedding and behaviour. They are not real customer records.
* A small share of days carry injected faults/anomalies with labels, so that
  anomaly detection can be measured.

Run:  python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calendar_pk import add_calendar_flags

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
START, END = "2024-01-01", "2026-11-30"
N_HOUSEHOLDS = 200
SEED = 42

BREAKDOWN = [
    "ac_kwh", "fans_coolers_kwh", "fridge_freezer_kwh",
    "lighting_kwh", "water_pump_kwh", "other_kwh",
]


# --------------------------------------------------------------------------- weather
def load_weather() -> pd.DataFrame:
    path = DATA / "weather_sukkur.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])

    import requests

    names = {
        "temperature_2m_max": "temp_max",
        "temperature_2m_min": "temp_min",
        "temperature_2m_mean": "temp_mean",
        "relative_humidity_2m_mean": "humidity",
        "apparent_temperature_max": "apparent_temp_max",
    }
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": 27.7052, "longitude": 68.8574,
            "start_date": START, "end_date": END,
            "daily": ",".join(names), "timezone": "Asia/Karachi",
        },
        timeout=60,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(daily["time"])})
    for api_name, col in names.items():
        df[col] = daily[api_name]
    df = df.interpolate(limit_direction="both")
    DATA.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    return df


# --------------------------------------------------------------------------- households
def make_households(n: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(n):
        income = rng.choice(["low", "middle", "upper"], p=[0.48, 0.40, 0.12])
        area = rng.choice(["urban", "semi-urban", "rural"], p=[0.60, 0.22, 0.18])
        feeder_p = {"urban": [0.50, 0.30, 0.20], "semi-urban": [0.20, 0.40, 0.40],
                    "rural": [0.05, 0.25, 0.70]}[area]
        feeder = rng.choice(["low-loss", "medium-loss", "high-loss"], p=feeder_p)
        members = int(np.clip(rng.poisson(4.4) + 2, 2, 14))

        if income == "low":
            size = rng.choice([60, 80, 120], p=[0.35, 0.40, 0.25])
        elif income == "middle":
            size = rng.choice([80, 120, 200], p=[0.20, 0.55, 0.25])
        else:
            size = rng.choice([200, 300, 500], p=[0.45, 0.35, 0.20])
        lo, hi = {60: (1, 2), 80: (2, 3), 120: (2, 4), 200: (3, 5),
                  300: (4, 6), 500: (5, 8)}[int(size)]
        rooms = int(rng.integers(lo, hi + 1))
        fans = int(np.clip(rooms + rng.integers(0, 2), 2, 10))
        dc_share = {"low": 0.12, "middle": 0.28, "upper": 0.45}[income]
        dc_fans = int(rng.binomial(fans, dc_share))
        bulbs = int(np.clip(rooms * 2 + rng.integers(0, 4), 3, 25))

        n_ac = {
            "low": rng.choice([0, 1], p=[0.94, 0.06]),
            "middle": rng.choice([0, 1, 2], p=[0.45, 0.42, 0.13]),
            "upper": rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]),
        }[income]
        inv_p = {"low": 0.2, "middle": 0.55, "upper": 0.75}[income]
        inverter = int(rng.binomial(n_ac, inv_p))
        non_inverter = int(n_ac - inverter)
        if n_ac:
            ac_hours = round(float(rng.uniform(3, 10)), 1)
            setpoint = int(rng.choice([18, 20, 22, 24, 26], p=[0.12, 0.20, 0.23, 0.25, 0.20]))
        else:
            ac_hours, setpoint = 0.0, 26  # neutral value when there is no AC

        coolers = 0
        if n_ac == 0:
            coolers = int(rng.choice([0, 1, 2], p=[0.65, 0.28, 0.07]))
        fridges = int({
            "low": rng.choice([0, 1], p=[0.45, 0.55]),
            "middle": rng.choice([0, 1, 2], p=[0.04, 0.84, 0.12]),
            "upper": rng.choice([1, 2], p=[0.55, 0.45]),
        }[income])
        flag = lambda p: int(rng.random() < p)  # noqa: E731
        freezer = flag({"low": 0.01, "middle": 0.12, "upper": 0.45}[income])
        pump = flag({"urban": 0.75, "semi-urban": 0.62, "rural": 0.45}[area])
        washer = flag({"low": 0.45, "middle": 0.90, "upper": 0.99}[income])
        iron = flag(0.88)
        tvs = int({
            "low": rng.choice([0, 1], p=[0.35, 0.65]),
            "middle": rng.choice([1, 2], p=[0.75, 0.25]),
            "upper": rng.choice([1, 2, 3], p=[0.30, 0.45, 0.25]),
        }[income])
        geyser = flag({"low": 0.0, "middle": 0.05, "upper": 0.18}[income])
        heater = flag({"low": 0.02, "middle": 0.10, "upper": 0.28}[income])
        ups_p = {"low": 0.22, "middle": 0.65, "upper": 0.85}[income]
        ups = flag(ups_p * (0.35 if feeder == "low-loss" else 1.0))

        load_kw = 1 if n_ac == 0 else min(4, 1 + n_ac)
        if n_ac == 0 and (fridges + freezer >= 2 or heater or geyser):
            load_kw = 2

        rows.append({
            "household_id": f"SKR-{i + 1:03d}",
            "income_group": income, "area_type": area, "feeder_category": feeder,
            "family_members": members, "house_size_sqyd": int(size), "rooms": rooms,
            "sanctioned_load_kw": int(load_kw), "ceiling_fans": fans, "dc_fans": dc_fans,
            "led_bulbs": bulbs, "inverter_acs": inverter, "non_inverter_acs": non_inverter,
            "ac_hours_per_day": ac_hours, "ac_setpoint_c": setpoint, "air_coolers": coolers,
            "refrigerators": fridges, "deep_freezer": freezer, "water_pump": pump,
            "washing_machine": washer, "iron": iron, "tv_count": tvs,
            "electric_geyser": geyser, "room_heater": heater, "ups": ups,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- simulation
def load_shedding(h, month: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Daily outage hours by SEPCO-style feeder category (0 h / ~6-10 h / ~12-18 h)."""
    n = len(month)
    summer = np.isin(month, [5, 6, 7, 8, 9])
    if h.feeder_category == "low-loss":
        hours = np.where(rng.random(n) < 0.04, rng.uniform(1, 4, n), 0.0)
    elif h.feeder_category == "medium-loss":
        hours = np.where(summer, 8.0, 6.0) + rng.normal(0, 1.2, n)
    else:
        hours = np.where(summer, 15.0, 12.0) + rng.normal(0, 1.6, n)
    faults = rng.random(n) < 0.02
    hours = np.where(faults, hours + rng.uniform(2, 8, n), hours)
    return np.clip(np.round(hours * 2) / 2, 0, 20)


def simulate(h, wx: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(wx)
    tmean, tmax, tmin = wx.temp_mean.values, wx.temp_max.values, wx.temp_min.values
    hum = wx.humidity.values
    month = wx.date.dt.month.values
    doy = wx.date.dt.dayofyear.values
    weekend, ramadan, eid = wx.is_weekend.values, wx.is_ramadan.values, wx.is_eid.values

    ls = load_shedding(h, month, rng)
    avail = 1 - 0.70 * ls / 24          # loads simply lost during an outage
    avail_cold = 1 - 0.35 * ls / 24     # fridges work harder once power returns

    # Fans and air coolers
    active = min(h.ceiling_fans, max(2, int(np.ceil(h.family_members / 2)) + 1))
    fan_kw = active / h.ceiling_fans * ((h.ceiling_fans - h.dc_fans) * 0.075 + h.dc_fans * 0.035)
    fan_hours = 18 * np.clip((tmean - 19) / 14, 0, 1)
    cooler_hours = 12 * np.clip((tmax - 30) / 8, 0, 1) * (1 - 0.35 * np.clip((hum - 55) / 30, 0, 1))
    fans = (fan_kw * fan_hours + h.air_coolers * 0.19 * cooler_hours) * avail

    # Air conditioners
    n_ac = h.inverter_acs + h.non_inverter_acs
    if n_ac:
        usage = 1 / (1 + np.exp(-(tmax - 33) / 2.2))
        setpoint_f = 1 + 0.055 * (24 - h.ac_setpoint_c)
        temp_f = 1 + 0.03 * np.clip(tmean - 30, -4, 10)
        humid_f = 1 + 0.15 * np.clip((hum - 50) / 30, 0, 1)
        kw = (h.inverter_acs * 0.90 + h.non_inverter_acs * 1.55) * (1.0 if n_ac == 1 else 0.82)
        ac = kw * h.ac_hours_per_day * usage * setpoint_f * temp_f * humid_f * avail
    else:
        ac = np.zeros(n)

    fridge = ((h.refrigerators * 1.05 + h.deep_freezer * 1.5)
              * (1 + 0.022 * np.clip(tmean - 20, -8, None)) * avail_cold)

    night_hours = 6.0 + 1.0 * np.cos(2 * np.pi * doy / 365.25)
    lights = h.led_bulbs * 0.012 * 0.55 * night_hours * avail * (1 + 0.2 * ramadan)

    if h.water_pump:
        hours = np.clip(0.45 + 0.018 * np.maximum(tmean - 25, 0) + 0.05 * (h.family_members - 6),
                        0.2, 2.0) * rng.lognormal(0, 0.2, n)
        pump = 0.75 * hours * (rng.random(n) < 0.95)
    else:
        pump = np.zeros(n)

    tv = h.tv_count * 0.08 * rng.uniform(3, 7, n) * avail * (1 + 0.15 * weekend)
    washer = h.washing_machine * 0.55 * (rng.random(n) < np.clip(3 / 7 + (h.family_members - 6) * 0.03, 0.2, 0.8))
    iron = h.iron * 0.28 * (h.family_members / 6) * (rng.random(n) < 0.8)
    geyser = h.electric_geyser * 3.2 * np.clip((18 - tmin) / 8, 0, 1)
    heater = h.room_heater * 5.0 * np.clip((12 - tmin) / 5, 0, 1)
    misc = 0.20 + 0.055 * h.family_members + (0.8 if h.income_group == "upper" else 0.0)
    ups = h.ups * np.clip(ls * 0.14, 0, 1.8)     # battery recharging losses
    other = tv + washer + iron + geyser + heater + misc * (1 + 0.1 * ramadan) + ups

    ac = ac * (1 + 0.08 * weekend) * (1 + 0.04 * ramadan) * (1 + 0.2 * eid)
    lights = lights * (1 + 0.25 * eid)
    other = other * (1 + 0.25 * eid)

    comps = np.vstack([ac, fans, fridge, lights, pump, other]).T
    efficiency = rng.lognormal(0, 0.13)              # hidden household habit factor
    comps = comps * efficiency * rng.lognormal(0, 0.09, n)[:, None]

    # ---- injected anomalies (labelled)
    label = np.array([""] * n, dtype=object)
    for _ in range(rng.poisson(1.4)):
        kind = rng.choice(["appliance_fault", "pump_left_running", "unusual_drop"], p=[0.45, 0.25, 0.30])
        if kind == "pump_left_running" and not h.water_pump:
            kind = "appliance_fault"
        dur = int({"appliance_fault": rng.integers(7, 26), "pump_left_running": rng.integers(3, 11),
                   "unusual_drop": rng.integers(10, 41)}[kind])
        start = int(rng.integers(45, n - dur - 1))
        sl = slice(start, start + dur)
        if any(label[max(0, start - 7):start + dur + 7]):
            continue
        total = comps[sl].sum(axis=1)
        if kind == "appliance_fault":           # e.g. leaking AC gas, fridge thermostat stuck
            target = 2 if h.refrigerators else 5
            comps[sl, target] += total * rng.uniform(0.35, 0.70)
        elif kind == "pump_left_running":
            comps[sl, 4] += rng.uniform(3, 6)
        else:                                    # e.g. meter problem or empty house
            comps[sl] *= rng.uniform(0.35, 0.60)
        label[sl] = kind

    out = pd.DataFrame(comps, columns=BREAKDOWN).round(3)
    out["load_shedding_hours"] = ls
    out["units_kwh"] = np.maximum(out[BREAKDOWN].sum(axis=1), 0.2).round(2)
    out["is_anomaly"] = (label != "").astype(int)
    out["anomaly_type"] = np.where(label == "", "none", label)
    return out


def main() -> None:
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    wx = add_calendar_flags(load_weather())
    households = make_households(N_HOUSEHOLDS, rng)

    frames = []
    for h in households.itertuples(index=False):
        sim = simulate(h, wx, np.random.default_rng(rng.integers(2**32)))
        frame = pd.concat([wx.reset_index(drop=True), sim], axis=1)
        frame.insert(1, "household_id", h.household_id)
        frames.append(frame)
    daily = pd.concat(frames, ignore_index=True)

    full = daily.merge(households, on="household_id", how="left")
    order = (["date", "household_id"]
             + [c for c in households.columns if c != "household_id"]
             + ["temp_max", "temp_min", "temp_mean", "humidity", "apparent_temp_max",
                "is_weekend", "is_ramadan", "is_eid", "load_shedding_hours", "units_kwh"]
             + BREAKDOWN + ["is_anomaly", "anomaly_type"])
    full = full[order]

    households.to_csv(DATA / "households.csv", index=False)
    full.to_csv(DATA / "electricity_consumption.csv", index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(full):,} daily records for {len(households)} households "
          f"({wx.date.min():%d %b %Y} - {wx.date.max():%d %b %Y}).")


if __name__ == "__main__":
    main()
