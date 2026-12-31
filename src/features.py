"""Feature engineering shared by training and the web app.

Only information known *before* consumption happens is used (household profile,
weather, calendar, load shedding). Appliance breakdown and anomaly labels are
never used as inputs.
"""
import numpy as np
import pandas as pd

INCOME_LEVEL = {"low": 0, "middle": 1, "upper": 2}
AREA_LEVEL = {"rural": 0, "semi-urban": 1, "urban": 2}

PROFILE_COLUMNS = [
    "family_members", "house_size_sqyd", "rooms", "ceiling_fans", "dc_fans", "led_bulbs",
    "inverter_acs", "non_inverter_acs", "ac_hours_per_day", "ac_setpoint_c", "air_coolers",
    "refrigerators", "deep_freezer", "water_pump", "washing_machine", "iron", "tv_count",
    "electric_geyser", "room_heater", "ups",
]
WEATHER_COLUMNS = ["temp_max", "temp_min", "temp_mean", "humidity", "apparent_temp_max"]

# +1: predicted units may only rise with this input, -1: only fall.
# Keeps "what if" answers physically sensible.
MONOTONIC = {
    "family_members": 1, "ceiling_fans": 1, "dc_fans": -1, "led_bulbs": 1,
    "inverter_acs": 1, "non_inverter_acs": 1, "ac_hours_per_day": 1, "ac_setpoint_c": -1,
    "air_coolers": 1, "refrigerators": 1, "deep_freezer": 1, "water_pump": 1,
    "washing_machine": 1, "iron": 1, "tv_count": 1, "electric_geyser": 1, "room_heater": 1,
    "ac_load": 1, "fan_load": 1, "cooler_load": 1, "fridge_load": 1,
    "load_shedding_hours": -1,
}

FRIENDLY_NAMES = {
    "ac_load": "AC load (units x hours x heat)", "fan_load": "Fan load (fans x heat)",
    "fridge_load": "Fridge/freezer load", "cooler_load": "Air cooler load",
    "load_shedding_hours": "Load-shedding hours", "family_members": "Family members",
    "house_size_sqyd": "House size (sq. yd)", "ac_setpoint_c": "AC temperature setting",
    "temp_min": "Night temperature", "temp_max": "Day temperature",
    "temp_mean": "Average temperature", "ups": "UPS / inverter battery",
    "electric_geyser": "Electric geyser", "room_heater": "Room heater",
    "ac_hours_per_day": "AC hours per day", "led_bulbs": "LED bulbs",
    "dc_fans": "DC inverter fans", "tv_count": "TVs", "cooling_degrees": "Cooling degrees",
    "heating_degrees": "Heating degrees", "apparent_temp_max": "Feels-like temperature",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[PROFILE_COLUMNS].astype(float).copy()
    X["income_level"] = df["income_group"].map(INCOME_LEVEL).astype(float)
    X["area_level"] = df["area_type"].map(AREA_LEVEL).astype(float)
    for col in WEATHER_COLUMNS + ["load_shedding_hours", "is_weekend", "is_ramadan", "is_eid"]:
        X[col] = df[col].astype(float)

    date = df["date"]
    X["month"] = date.dt.month
    X["day_of_week"] = date.dt.dayofweek
    angle = 2 * np.pi * date.dt.dayofyear / 365.25
    X["season_sin"], X["season_cos"] = np.sin(angle), np.cos(angle)

    # engineered interactions
    hot = np.clip(df["temp_max"] - 28, 0, None)
    warm = np.clip(df["temp_mean"] - 19, 0, None)
    X["cooling_degrees"] = np.clip(df["temp_mean"] - 24, 0, None)
    X["heating_degrees"] = np.clip(18 - df["temp_mean"], 0, None)
    X["ac_load"] = (0.6 * df["inverter_acs"] + df["non_inverter_acs"]) * df["ac_hours_per_day"] * hot / 10
    X["fan_load"] = (df["ceiling_fans"] - 0.55 * df["dc_fans"]) * warm / 10
    X["cooler_load"] = df["air_coolers"] * np.clip(df["temp_max"] - 30, 0, None) / 10
    X["fridge_load"] = ((df["refrigerators"] + 1.3 * df["deep_freezer"])
                        * (1 + 0.02 * np.clip(df["temp_mean"] - 20, 0, None)))
    return X
