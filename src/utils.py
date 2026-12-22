"""Small helpers shared by every step: logging, saving, AQI math, comparison days."""
import json
import time

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- housekeeping
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_dirs():
    for d in [C.RAW, C.INTERIM, C.PROCESSED, C.FIG, C.TAB, C.TABLEAU]:
        d.mkdir(parents=True, exist_ok=True)


def save_table(df, name, index=False):
    path = C.TAB / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def save_json(obj, name):
    path = C.TAB / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    return path


def load_json(name, default=None):
    path = C.TAB / f"{name}.json"
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d %H:%M")
    return str(x)


def study_hours():
    """Every local clock hour in the study window."""
    return pd.date_range(f"{C.STUDY_START} 00:00", f"{C.STUDY_END} 23:00", freq="h")


def study_days():
    return pd.date_range(C.STUDY_START, C.STUDY_END, freq="D")


# ---------------------------------------------------------------- AQI
# PM2.5 breakpoints of the EPA AQI as they stood in June 2023 (EPA tightened the
# "Good" band in 2024). We use the 2023 scale because it is what people saw on
# their phones that week. Each row: (low conc, high conc, low AQI, high AQI).
PM25_BREAKPOINTS_2023 = [
    (0.0, 12.0, 0, 50),
    (12.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5, 250.4, 201, 300),
    (250.5, 350.4, 301, 400),
    (350.5, 500.4, 401, 500),
]

AQI_CATEGORIES = [
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
    "Very Unhealthy",
    "Hazardous",
]
AQI_SHORT = {
    "Good": "Good",
    "Moderate": "Moderate",
    "Unhealthy for Sensitive Groups": "Sensitive",
    "Unhealthy": "Unhealthy",
    "Very Unhealthy": "Very unhealthy",
    "Hazardous": "Hazardous",
}


def pm25_to_aqi(conc):
    """Concentration (micrograms per cubic meter) -> AQI, the EPA's piecewise-linear formula.

    AQI = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo, with C truncated to one decimal.
    """
    c = np.floor(np.asarray(conc, dtype=float) * 10) / 10
    out = np.full(c.shape, np.nan)
    for c_lo, c_hi, i_lo, i_hi in PM25_BREAKPOINTS_2023:
        m = (c >= c_lo) & (c <= c_hi)
        out[m] = (i_hi - i_lo) / (c_hi - c_lo) * (c[m] - c_lo) + i_lo
    out[c > 500.4] = 500
    return np.round(out)


def aqi_category(aqi):
    a = np.asarray(aqi, dtype=float)
    cats = np.select(
        [a <= 50, a <= 100, a <= 150, a <= 200, a <= 300, a > 300],
        AQI_CATEGORIES,
        default="",
    )
    cats = np.where(np.isnan(a), None, cats)
    return cats


def nowcast(values):
    """EPA NowCast for PM2.5: the weighted 12-hour average that AirNow shows as 'current' AQI.

    For hour t, take the last 12 hourly values c1 (most recent) ... c12.
    w = 1 - (max - min) / max, floored at 0.5. NowCast = sum(w^(i-1) c_i) / sum(w^(i-1)).
    Needs at least 2 of the 3 most recent hours. Fast-changing air gets a small w,
    so recent hours dominate; steady air gets w near 1, close to a plain average.
    """
    v = np.asarray(values, dtype=float)
    out = np.full(len(v), np.nan)
    for t in range(len(v)):
        window = v[max(0, t - 11): t + 1][::-1]          # most recent first
        if np.sum(~np.isnan(window[:3])) < 2:
            continue
        valid = ~np.isnan(window)
        c = window[valid]
        pos = np.arange(len(window))[valid]              # 0 = this hour, 1 = an hour ago...
        cmax, cmin = c.max(), c.min()
        w = 1.0 if cmax <= 0 else max(1 - (cmax - cmin) / cmax, 0.5)
        weights = w ** pos
        out[t] = np.sum(weights * c) / np.sum(weights)
    return out


# ---------------------------------------------------------------- comparison days
def comparison_days(day, day_info, weeks=C.COMPARE_WEEKS):
    """Same weekday 1 and 2 weeks before and after, keeping only 'clean' days.

    Clean = inside the window, not smoke-affected, not a holiday, and not rainy in the daytime.
    """
    day = pd.Timestamp(day)
    info = day_info.set_index("date")
    picks = []
    for w in weeks:
        d = day + pd.Timedelta(weeks=w)
        if d not in info.index:
            continue
        row = info.loc[d]
        if row["smoke_affected"] or row["holiday"]:
            continue
        if row["daytime_precip_in"] > C.RAINY_DAY_INCHES:
            continue
        picks.append(d)
    return picks


def fmt_pct(x, digits=0, signed=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    s = f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"
    return s.replace("-", "−")


def fmt_int(x):
    return f"{int(round(x)):,}"
