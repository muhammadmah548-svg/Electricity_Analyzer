"""Pakistan calendar events that change household electricity use.

Islamic dates depend on moon sighting; 2027 dates are approximate.
"""
import numpy as np
import pandas as pd

RAMADAN = [
    ("2024-03-12", "2024-04-09"),
    ("2025-03-02", "2025-03-30"),
    ("2026-02-19", "2026-03-20"),
    ("2027-02-08", "2027-03-09"),
]
EID = [
    ("2024-04-10", "2024-04-12"), ("2024-06-17", "2024-06-19"),
    ("2025-03-31", "2025-04-02"), ("2025-06-07", "2025-06-09"),
    ("2026-03-21", "2026-03-23"), ("2026-05-27", "2026-05-29"),
    ("2027-03-10", "2027-03-12"), ("2027-05-17", "2027-05-19"),
]


def _in_ranges(dates: pd.Series, ranges) -> np.ndarray:
    mask = np.zeros(len(dates), dtype=bool)
    values = dates.values
    for start, end in ranges:
        mask |= (values >= np.datetime64(start)) & (values <= np.datetime64(end))
    return mask.astype(int)


def add_calendar_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add is_weekend (Sunday), is_ramadan and is_eid columns from `date`."""
    out = df.copy()
    out["is_weekend"] = (out["date"].dt.dayofweek == 6).astype(int)
    out["is_ramadan"] = _in_ranges(out["date"], RAMADAN)
    out["is_eid"] = _in_ranges(out["date"], EID)
    return out
