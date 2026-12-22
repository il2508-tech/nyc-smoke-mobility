"""
Make FAKE raw files in exactly the formats the real sources use, with known effects planted.

Why: the real data cannot be downloaded everywhere, and even when it can, you cannot check
a method on data whose true answer nobody knows. Here we KNOW the answer, because we wrote
it in. If the pipeline recovers the planted effects, the method works; then you run it on
the real data.

Planted on purpose:
  - casual riders cut back much more than members as the AQI category worsens
  - members cut back less during commute hours, e-bike riders less than classic riders
  - stations in richer neighborhoods lose more trips in smoke than poorer ones
  - casual trips get shorter and are less often round trips in bad air
  - smoke days are a few degrees cooler (smoke blocks sun), a trap for a model without weather
And the mess real files have: duplicates, negative durations, unreadable timestamps,
missing stations, a legacy bike label, trips outside the window, monitor gaps, negative
and impossible PM2.5 values, EPA times in standard time.

Run on its own:  python -m tests.make_synthetic_data   (run_all.py --synthetic calls it)
"""
import io
import json
import os
import zipfile
from pathlib import Path

os.environ["SMOKE_SYNTHETIC"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from shapely.geometry import Point, box, shape  # noqa: E402

from src import config as C  # noqa: E402
from src.s04_context import borough_from_zip  # noqa: E402
from src.utils import AQI_CATEGORIES, aqi_category, log, nowcast, pm25_to_aqi  # noqa: E402

assert C.SYNTHETIC, "config was imported before SMOKE_SYNTHETIC was set"
RNG = np.random.default_rng(42)

# ------------------------------------------------------------------ planted truth
DOSE = {
    "member": {"Good": 1.00, "Moderate": 0.99, "Unhealthy for Sensitive Groups": 0.93, "Unhealthy": 0.85,
               "Very Unhealthy": 0.76, "Hazardous": 0.66},
    "casual": {"Good": 1.00, "Moderate": 0.97, "Unhealthy for Sensitive Groups": 0.82, "Unhealthy": 0.65,
               "Very Unhealthy": 0.50, "Hazardous": 0.40},
}
EBIKE_EXPONENT = 0.7            # e-bike multiplier = m ** 0.7 (a smaller drop)
MEMBER_COMMUTE_EXPONENT = 0.6   # members' commute-hour multiplier = m ** 0.6
INCOME_SLOPE = 0.5              # station exponent = 1 + 0.5 * z(log income): richer = bigger drop
CASUAL_DURATION_FACTOR = 0.85   # casual trips 15% shorter in USG-or-worse air
CASUAL_ROUNDTRIP_FACTOR = 0.7   # casual round trips 30% less common in USG-or-worse air
BAD_AIR = {"Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"}
# Pent-up demand: casual riders come back a little extra on the weekend after the smoke.
CASUAL_REBOUND = {"2023-06-10": 1.10, "2023-06-11": 1.08}

PROFILES = {
    ("member", False): [0.06, 0.03, 0.02, 0.02, 0.04, 0.15, 0.45, 0.95, 1.25, 0.85, 0.55, 0.55,
                        0.62, 0.62, 0.62, 0.72, 1.00, 1.32, 1.15, 0.82, 0.60, 0.42, 0.28, 0.14],
    ("member", True): [0.15, 0.09, 0.06, 0.04, 0.04, 0.07, 0.15, 0.28, 0.45, 0.62, 0.78, 0.88,
                       0.92, 0.95, 0.95, 0.92, 0.90, 0.85, 0.75, 0.60, 0.45, 0.35, 0.28, 0.20],
    ("casual", False): [0.10, 0.06, 0.04, 0.03, 0.03, 0.05, 0.12, 0.25, 0.35, 0.35, 0.42, 0.55,
                        0.68, 0.75, 0.80, 0.85, 0.92, 1.00, 0.95, 0.80, 0.60, 0.42, 0.30, 0.18],
    ("casual", True): [0.25, 0.15, 0.10, 0.06, 0.05, 0.06, 0.12, 0.25, 0.45, 0.70, 0.95, 1.15,
                       1.30, 1.38, 1.40, 1.38, 1.30, 1.20, 1.05, 0.85, 0.62, 0.45, 0.35, 0.30],
}
BASE = {"member": 180.0, "casual": 60.0}
EBIKE_SHARE = {"member": 0.30, "casual": 0.24}


def hours_since(hours, t0):
    return (hours - t0) / pd.Timedelta(hours=1)


# ------------------------------------------------------------------ air
def true_pm25(hours):
    t0 = hours[0]
    t = np.asarray(hours_since(hours, t0), dtype=float)

    def bump(center, peak, width):
        c = (pd.Timestamp(center) - t0) / pd.Timedelta(hours=1)
        return peak * np.exp(-0.5 * ((t - c) / width) ** 2)

    ar = np.zeros(len(t))
    eps = RNG.normal(0, 0.06, len(t))
    for i in range(1, len(t)):
        ar[i] = 0.97 * ar[i - 1] + eps[i]
    hod = hours.hour.to_numpy()
    base = 7.5 * np.exp(ar) * (1 + 0.25 * np.sin(2 * np.pi * (hod - 8) / 24))
    smoke = (bump("2023-06-06 21:00", 150, 4) + bump("2023-06-07 08:00", 110, 4)
             + bump("2023-06-07 17:00", 310, 3.5) + bump("2023-06-08 07:00", 140, 5)
             + bump("2023-06-08 16:00", 60, 5) + bump("2023-06-09 12:00", 25, 6)
             + bump("2023-06-29 13:00", 80, 6) + bump("2023-06-30 11:00", 50, 6)
             + bump("2023-05-20 15:00", 15, 6))
    return base + smoke


SITES = [  # state, county, site, lat, lng, file, POCs
    ("36", "005", "0110", 40.8160, -73.9020, "88101", [1]),
    ("36", "005", "0133", 40.8680, -73.8780, "88101", [1, 3]),
    ("36", "047", "0052", 40.6410, -73.9640, "88101", [1]),
    ("36", "047", "0122", 40.7320, -73.9470, "88502", [3]),
    ("36", "061", "0115", 40.8160, -73.9460, "88101", [1]),
    ("36", "061", "0128", 40.7140, -73.9870, "88101", [1]),
    ("36", "061", "0135", 40.7400, -73.9900, "88502", [3]),
    ("36", "081", "0124", 40.7360, -73.8220, "88101", [1]),
    ("36", "081", "0125", 40.7840, -73.8470, "88502", [3]),
    ("36", "085", "0055", 40.5960, -74.1260, "88101", [1]),
    ("34", "003", "0010", 40.9000, -74.0300, "88101", [1]),   # New Jersey: must be filtered out
    ("34", "017", "0006", 40.7310, -74.0670, "88101", [1]),
]
COUNTY_NAMES = {"005": "Bronx", "047": "Kings", "061": "New York", "081": "Queens", "085": "Richmond",
                "003": "Bergen", "017": "Hudson"}


def write_epa(hours, pm):
    local = hours.tz_localize(C.TIMEZONE)
    utc = local.tz_convert("UTC")
    std = utc - pd.Timedelta(hours=5)                       # EPA "local" = standard time, no DST
    rows = {"88101": [], "88502": []}
    for state, county, site, lat, lng, fcode, pocs in SITES:
        factor = RNG.uniform(0.85, 1.15)
        for poc in pocs:
            v = pm * factor * np.exp(RNG.normal(0, 0.12, len(pm))) + RNG.normal(0, 0.8, len(pm))
            keep = RNG.random(len(pm)) > 0.02
            if site == "0128":                              # a monitor offline for three days
                keep &= ~((hours >= "2023-06-01") & (hours < "2023-06-04"))
            spike = RNG.random(len(pm)) < 0.0003
            v = np.where(spike, 1500.0, v)
            for i in np.where(keep)[0]:
                rows[fcode].append([
                    state, county, site, fcode, str(poc), f"{lat:.6f}", f"{lng:.6f}", "WGS84",
                    "PM2.5 - Local Conditions" if fcode == "88101" else "Acceptable PM2.5 AQI & Speciation Mass",
                    std[i].strftime("%Y-%m-%d"), std[i].strftime("%H:%M"),
                    utc[i].strftime("%Y-%m-%d"), utc[i].strftime("%H:%M"),
                    f"{v[i]:.1f}", "Micrograms/cubic meter (LC)", "2", "", "", "FEM", "209",
                    "Met One BAM-1022 Mass Monitor w/ VSCC - Beta Attenuation",
                    "New York" if state == "36" else "New Jersey", COUNTY_NAMES[county], "2024-03-01"])
    cols = ["State Code", "County Code", "Site Num", "Parameter Code", "POC", "Latitude", "Longitude", "Datum",
            "Parameter Name", "Date Local", "Time Local", "Date GMT", "Time GMT", "Sample Measurement",
            "Units of Measure", "MDL", "Uncertainty", "Qualifier", "Method Type", "Method Code", "Method Name",
            "State Name", "County Name", "Date of Last Change"]
    out = C.RAW / "epa"
    out.mkdir(parents=True, exist_ok=True)
    for fcode, r in rows.items():
        df = pd.DataFrame(r, columns=cols)
        buf = io.StringIO()
        df.to_csv(buf, index=False, quoting=1)
        with zipfile.ZipFile(out / f"hourly_{fcode}_2023.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"hourly_{fcode}_2023.csv", buf.getvalue())
    log(f"  EPA: {sum(len(r) for r in rows.values()):,} monitor-hours")


# ------------------------------------------------------------------ weather
def make_weather(hours):
    day_index = ((hours.normalize() - pd.Timestamp(C.STUDY_START)).days).to_numpy()
    hod = hours.hour.to_numpy()
    days = pd.date_range(C.STUDY_START, C.STUDY_END, freq="D")
    day_noise = pd.Series(RNG.normal(0, 3.0, len(days)), index=days)
    temp = (66 + 12 * day_index / 92 + 8 * np.sin(2 * np.pi * (hod - 9) / 24)
            + day_noise.reindex(hours.normalize()).to_numpy())
    smoke_days = hours.normalize().isin(pd.to_datetime(C.MAIN_EVENT_DAYS))
    temp = temp - 6 * smoke_days                           # smoke shades the city
    precip = np.zeros(len(hours))
    blocked = pd.to_datetime(["2023-06-05", "2023-06-06", "2023-06-07", "2023-06-08", "2023-06-09",
                              "2023-06-28", "2023-06-29", "2023-06-30", "2023-07-01"])
    candidates = [d for d in days if d not in blocked]
    for d in RNG.choice(candidates, size=16, replace=False):
        start = pd.Timestamp(d) + pd.Timedelta(hours=int(RNG.integers(6, 19)))
        for k in range(int(RNG.integers(2, 7))):
            i = hours.get_indexer([start + pd.Timedelta(hours=k)])[0]
            if i >= 0:
                precip[i] = round(RNG.uniform(0.02, 0.25), 3)
    rh = np.clip(62 + 15 * (precip > 0) - 0.4 * (temp - 70) + RNG.normal(0, 8, len(hours)), 15, 100)
    wind = np.clip(8 + 3 * np.sin(2 * np.pi * (hod - 14) / 24) + RNG.normal(0, 2.5, len(hours)), 0, 30)
    return pd.DataFrame({"hour": hours, "temp_f": temp, "precip_in": precip, "rh": rh, "wind_mph": wind})


def write_weather(w):
    out = C.RAW / "weather"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "latitude": 40.78, "longitude": -73.97, "generationtime_ms": 1.2, "utc_offset_seconds": -14400,
        "timezone": "America/New_York", "timezone_abbreviation": "EDT", "elevation": 42.0,
        "hourly_units": {"time": "iso8601", "temperature_2m": "°F", "relative_humidity_2m": "%",
                         "precipitation": "inch", "wind_speed_10m": "mp/h"},
        "hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in w["hour"]],
                   "temperature_2m": [round(float(x), 1) for x in w["temp_f"]],
                   "relative_humidity_2m": [int(round(x)) for x in w["rh"]],
                   "precipitation": [round(float(x), 3) for x in w["precip_in"]],
                   "wind_speed_10m": [round(float(x), 1) for x in w["wind_mph"]]},
    }
    (out / "open_meteo_hourly.json").write_text(json.dumps(payload), encoding="utf-8")


# ------------------------------------------------------------------ geography + income
def get_geo():
    out = C.RAW / "geo"
    out.mkdir(parents=True, exist_ok=True)
    gj, xw = out / "MODZCTA_2010_WGS1984.geo.json", out / "ZCTA-to-MODZCTA.csv"
    try:
        for url, dest in [(C.MODZCTA_GEOJSON, gj), (C.ZCTA_TO_MODZCTA, xw)]:
            if not dest.exists():
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                dest.write_bytes(r.content)
    except requests.RequestException:
        log("  could not fetch real neighborhood boundaries; using a simple grid instead")
        feats, rows = [], []
        zips = [str(z) for z in range(10001, 10031)] + [str(z) for z in range(11201, 11221)]
        for k, z in enumerate(zips):
            if z.startswith("100"):
                x0, y0 = -74.02 + (k % 5) * 0.012, 40.70 + (k // 5) * 0.015
            else:
                j = k - 30
                x0, y0 = -74.00 + (j % 5) * 0.015, 40.63 + (j // 5) * 0.015
            poly = box(x0, y0, x0 + 0.012, y0 + 0.015)
            feats.append({"type": "Feature", "properties": {"MODZCTA": z, "label": z},
                          "geometry": json.loads(json.dumps(poly.__geo_interface__))})
            rows.append((z, z))
        gj.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
        pd.DataFrame(rows, columns=["ZCTA", "MODZCTA"]).to_csv(xw, index=False)
    g = json.loads(gj.read_text(encoding="utf-8"))
    areas = []
    for f in g["features"]:
        mz = str(f["properties"]["MODZCTA"])
        b = borough_from_zip(mz)
        if b and mz != "99999":
            areas.append({"modzcta": mz, "borough": b, "geometry": shape(f["geometry"])})
    return pd.DataFrame(areas), pd.read_csv(xw, dtype=str)


def write_income(areas, xw):
    mean_log = {"Manhattan": np.log(105000), "Brooklyn": np.log(72000), "Queens": np.log(75000),
                "Bronx": np.log(45000), "Staten Island": np.log(88000)}
    area_inc = {r.modzcta: float(np.exp(RNG.normal(mean_log[r.borough], 0.35))) for r in areas.itertuples()}
    rows = [["NAME", "B19013_001E", "B01003_001E", "zip code tabulation area"]]
    for z, mz in zip(xw["ZCTA"], xw["MODZCTA"]):
        inc = area_inc.get(mz)
        val = -666666666 if inc is None or RNG.random() < 0.02 else int(inc * np.exp(RNG.normal(0, 0.05)))
        rows.append([f"ZCTA5 {z}", str(val), str(int(RNG.integers(3000, 90000))), z])
    rows.append(["ZCTA5 00601", "17526", "16834", "00601"])     # not NYC: must be ignored
    out = C.RAW / "census"
    out.mkdir(parents=True, exist_ok=True)
    (out / "acs_zcta_income.json").write_text(json.dumps(rows), encoding="utf-8")
    return area_inc


def make_stations(areas, area_inc, n=450):
    weights = {"Manhattan": 0.50, "Brooklyn": 0.30, "Queens": 0.12, "Bronx": 0.08}
    pool = areas[areas["borough"].isin(weights)].reset_index(drop=True)
    w = pool["borough"].map(weights) / pool["borough"].map(pool["borough"].value_counts())
    picks = RNG.choice(len(pool), size=n, p=(w / w.sum()).to_numpy())
    rows, used = [], set()
    for k, i in enumerate(picks):
        geom = pool.loc[i, "geometry"]
        minx, miny, maxx, maxy = geom.bounds
        for _ in range(200):
            p = Point(RNG.uniform(minx, maxx), RNG.uniform(miny, maxy))
            if geom.contains(p):
                break
        sid = f"{RNG.integers(2000, 8800)}.{RNG.integers(0, 99):02d}"
        while sid in used:
            sid = f"{RNG.integers(2000, 8800)}.{RNG.integers(0, 99):02d}"
        used.add(sid)
        rows.append({"station_id": sid, "name": f"Synthetic Ave & {k + 1} St", "lat": p.y, "lng": p.x,
                     "modzcta": pool.loc[i, "modzcta"], "income": area_inc[pool.loc[i, "modzcta"]]})
    st = pd.DataFrame(rows)
    st["pop"] = np.exp(RNG.normal(0, 0.8, n))
    st["leisure"] = RNG.random(n) < 0.15
    z = np.log(st["income"])
    st["z"] = (z - z.mean()) / z.std()
    st["exponent"] = np.clip(1 + INCOME_SLOPE * st["z"], 0.3, 1.7)
    return st


# ------------------------------------------------------------------ ridership
def hourly_lambdas(hours, w, cats):
    hod = hours.hour.to_numpy()
    date = hours.normalize()
    holiday = date.isin(pd.to_datetime(C.HOLIDAYS))
    weekend = (hours.dayofweek.to_numpy() >= 5) | holiday
    day_index = ((date - pd.Timestamp(C.STUDY_START)).days).to_numpy()
    commute = (~weekend) & np.isin(hod, C.COMMUTE_HOURS)
    days = pd.date_range(C.STUDY_START, C.STUDY_END, freq="D")
    common = pd.Series(RNG.normal(0, 0.035, len(days)), index=days)
    temp_mult = np.exp(-0.5 * ((w["temp_f"].to_numpy() - 74) / 18) ** 2)
    rain = w["precip_in"].to_numpy() >= 0.01
    rain_prev = np.r_[False, rain[:-1]]
    wind_mult = np.exp(-0.012 * (w["wind_mph"].to_numpy() - 8))
    season = 1 + 0.12 * day_index / 92
    lam, lam0 = {}, {}
    for g in ["member", "casual"]:
        own = pd.Series(RNG.normal(0, 0.025, len(days)), index=days)
        noise = np.exp(common.reindex(date).to_numpy() + own.reindex(date).to_numpy())
        prof = np.where(weekend, np.array(PROFILES[(g, True)])[hod], np.array(PROFILES[(g, False)])[hod])
        rain_mult = np.where(rain, 0.55 if g == "member" else 0.35, 1.0) * np.where(rain_prev, 0.88, 1.0)
        base = BASE[g] * prof * season * temp_mult * rain_mult * wind_mult * np.where(holiday, 0.92, 1.0) * noise
        m = np.array([DOSE[g][c] for c in cats])
        expo = np.where((g == "member") & commute, MEMBER_COMMUTE_EXPONENT, 1.0)
        rebound = np.ones(len(hours))
        if g == "casual":
            for d, f in CASUAL_REBOUND.items():
                rebound[date == pd.Timestamp(d)] = f
        for bike, share in [("classic_bike", 1 - EBIKE_SHARE[g]), ("electric_bike", EBIKE_SHARE[g])]:
            e = expo * (EBIKE_EXPONENT if bike == "electric_bike" else 1.0)
            lam[(g, bike)] = base * share * m ** e * rebound
            lam0[(g, bike)] = base * share
    return lam, lam0, commute


def planted_main_event_change(hours, lam, lam0):
    main = hours.normalize().isin(pd.to_datetime(C.MAIN_EVENT_DAYS))
    sets = {"all": list(lam), "member": [k for k in lam if k[0] == "member"],
            "casual": [k for k in lam if k[0] == "casual"],
            "classic_bike": [k for k in lam if k[1] == "classic_bike"],
            "electric_bike": [k for k in lam if k[1] == "electric_bike"]}
    return {s: float(sum(lam[k][main].sum() for k in ks) / sum(lam0[k][main].sum() for k in ks) - 1)
            for s, ks in sets.items()}


def planted_recovery(hours, lam, lam0):
    """Share of the June 6-8 lost trips made up by the end of the rebound window."""
    day = hours.normalize()
    ev = day.isin(pd.to_datetime(C.MAIN_EVENT_DAYS))
    win = (day >= pd.Timestamp(C.MAIN_EVENT_DAYS[0])) & (day <= pd.Timestamp(C.REBOUND_END))
    sets = {"all": list(lam), "member": [k for k in lam if k[0] == "member"],
            "casual": [k for k in lam if k[0] == "casual"]}
    out = {}
    for s, ks in sets.items():
        gap = sum(lam0[k] - lam[k] for k in ks)
        out[s] = float(1 - gap[win].sum() / gap[ev].sum())
    return out


def planted_after_week(hours, lam, lam0, smoke_days):
    day = hours.normalize()
    aft = ((day > pd.Timestamp(C.MAIN_EVENT_DAYS[-1])) & (day <= pd.Timestamp(C.REBOUND_END))
           & ~day.isin(smoke_days))
    sets = {"all": list(lam), "member": [k for k in lam if k[0] == "member"],
            "casual": [k for k in lam if k[0] == "casual"]}
    return {s: float(sum(lam[k][aft].sum() for k in ks) / sum(lam0[k][aft].sum() for k in ks) - 1)
            for s, ks in sets.items()}


def make_trips(hours, lam, cats, stations):
    n_st = len(stations)
    pop = stations["pop"].to_numpy()
    base_w = {"member": pop * np.where(stations["leisure"], 0.8, 1.0),
              "casual": pop * np.where(stations["leisure"], 3.0, 1.0)}
    expo = stations["exponent"].to_numpy()
    end_w = pop / pop.sum()
    bad = np.isin(cats, list(BAD_AIR))
    hours_ns = hours.to_numpy()
    G, B, START, DUR, ST, END = [], [], [], [], [], []
    for (g, bike), lam_h in lam.items():
        counts = RNG.poisson(lam_h)
        m = np.array([DOSE[g][c] for c in cats])
        probs = {}
        for i in np.where(counts > 0)[0]:
            n = int(counts[i])
            if m[i] not in probs:
                p = base_w[g] * m[i] ** (expo - 1)         # richer areas lose relatively more
                probs[m[i]] = p / p.sum()
            st = RNG.choice(n_st, size=n, p=probs[m[i]])
            START.append(hours_ns[i] + (RNG.uniform(0, 3600, n) * 1e9).astype("timedelta64[ns]"))
            med = 10.0 if g == "member" else 17.0 * (CASUAL_DURATION_FACTOR if bad[i] else 1.0)
            DUR.append(np.exp(RNG.normal(np.log(med), 0.55 if g == "member" else 0.7, n)))
            rt_p = 0.02 if g == "member" else 0.12 * (CASUAL_ROUNDTRIP_FACTOR if bad[i] else 1.0)
            END.append(np.where(RNG.random(n) < rt_p, st, RNG.choice(n_st, size=n, p=end_w)))
            ST.append(st)
            G.append(np.full(n, g))
            B.append(np.full(n, bike))
    start = np.concatenate(START)
    dur = np.concatenate(DUR)
    t = pd.DataFrame({"g": np.concatenate(G), "bike": np.concatenate(B), "start": start,
                      "end": start + (dur * 60e9).astype("timedelta64[ns]"),
                      "st": np.concatenate(ST), "end_st": np.concatenate(END)})
    s = stations.reset_index(drop=True)
    t["ride_id"] = [f"{x:016X}" for x in RNG.integers(0, 2 ** 63, len(t))]
    t["rideable_type"] = t["bike"]
    t["member_casual"] = t["g"]
    t["start_station_name"] = s["name"].to_numpy()[t["st"]]
    t["start_station_id"] = s["station_id"].to_numpy()[t["st"]]
    t["end_station_name"] = s["name"].to_numpy()[t["end_st"]]
    t["end_station_id"] = s["station_id"].to_numpy()[t["end_st"]]
    jit = np.where(t["bike"] == "electric_bike", 0.0004, 0.0)
    t["start_lat"] = s["lat"].to_numpy()[t["st"]] + RNG.normal(0, 1, len(t)) * jit
    t["start_lng"] = s["lng"].to_numpy()[t["st"]] + RNG.normal(0, 1, len(t)) * jit
    t["end_lat"] = s["lat"].to_numpy()[t["end_st"]] + RNG.normal(0, 1, len(t)) * jit
    t["end_lng"] = s["lng"].to_numpy()[t["end_st"]] + RNG.normal(0, 1, len(t)) * jit
    return t


def add_mess(t):
    """The problems real trip files have, in roughly realistic amounts."""
    n = len(t)
    t = t.copy()
    pick = lambda share: RNG.random(n) < share
    m = pick(0.0015)                                       # end before start
    t.loc[m, ["start", "end"]] = t.loc[m, ["end", "start"]].to_numpy()
    m = pick(0.003)                                        # false starts
    t.loc[m, "end"] = t.loc[m, "start"] + pd.to_timedelta(RNG.uniform(5, 50, m.sum()), unit="s")
    m = pick(0.001)                                        # lost bikes
    t.loc[m, "end"] = t.loc[m, "start"] + pd.to_timedelta(RNG.uniform(200, 2000, m.sum()), unit="m")
    m = pick(0.004) & (t["bike"] == "electric_bike").to_numpy()   # e-bike left away from a dock
    t.loc[m, ["start_station_name", "start_station_id"]] = ""
    m = pick(0.005) & (t["bike"] == "classic_bike").to_numpy() & (t["start"] < "2023-06-01").to_numpy()
    t.loc[m, "rideable_type"] = "docked_bike"              # the legacy label
    t["started_at"] = t["start"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    t["ended_at"] = t["end"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    june_on = (t["start"] >= "2023-06-01").to_numpy()      # June and July files drop the milliseconds
    t.loc[june_on, "started_at"] = t.loc[june_on, "started_at"].str[:19]
    t.loc[june_on, "ended_at"] = t.loc[june_on, "ended_at"].str[:19]
    m = pick(0.0003)
    t.loc[m, "started_at"] = RNG.choice(["", "NULL", "2023-06-31 25:61:00"], size=m.sum())
    m = pick(0.0002)
    t.loc[m, "member_casual"] = ""
    m = pick(0.0005)
    t.loc[m, "member_casual"] = "Member"
    m = pick(0.0005)
    t.loc[m, "start_lat"] = np.nan
    dupes = t.sample(frac=0.003, random_state=7)           # the same trip exported twice
    t = pd.concat([t, dupes], ignore_index=True)
    return t


def spill_rows(t, when, k):
    s = t.sample(k, random_state=11).copy()
    s["start"] = pd.Timestamp(when) + pd.to_timedelta(RNG.uniform(0, 3500, k), unit="s")
    s["started_at"] = s["start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    s["ended_at"] = (s["start"] + pd.Timedelta(minutes=12)).dt.strftime("%Y-%m-%d %H:%M:%S")
    s["ride_id"] = [f"{x:016X}" for x in RNG.integers(0, 2 ** 63, k)]
    return s


TRIP_COLS = ["ride_id", "rideable_type", "started_at", "ended_at", "start_station_name", "start_station_id",
             "end_station_name", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng", "member_casual"]


def write_citibike(t):
    out = C.RAW / "citibike"
    out.mkdir(parents=True, exist_ok=True)
    for c in ["start_lat", "start_lng", "end_lat", "end_lng"]:
        t[c] = t[c].round(6)
    t["file_month"] = t["start"].dt.strftime("%Y%m")
    t.loc[t["started_at"].isin(["", "NULL"]) | t["started_at"].str.startswith("2023-06-31"), "file_month"] = "202306"
    # Trips that start just outside the window sit in the May and July files, so the
    # window filter has something to catch.
    t.loc[t["start"] < pd.Timestamp(C.STUDY_START), "file_month"] = "202305"
    t.loc[t["start"] > pd.Timestamp(f"{C.STUDY_END} 23:59:59"), "file_month"] = "202307"
    # Small April and August files that the extraction must ignore.
    t = pd.concat([t, t.sample(50, random_state=1).assign(file_month="202304"),
                   t.sample(50, random_state=2).assign(file_month="202308")], ignore_index=True)
    outer = zipfile.ZipFile(out / "2023-citibike-tripdata.zip", "w", zipfile.ZIP_STORED)
    for month, g in t.groupby("file_month"):
        g = g.sample(frac=1.0, random_state=3)
        inner_buf = io.BytesIO()
        with zipfile.ZipFile(inner_buf, "w", zipfile.ZIP_DEFLATED) as inner:
            for k, start in enumerate(range(0, len(g), 100_000)):
                buf = io.StringIO()
                g.iloc[start:start + 100_000][TRIP_COLS].to_csv(buf, index=False, quoting=2)
                inner.writestr(f"{month}-citibike-tripdata_{k + 1}.csv", buf.getvalue())
        outer.writestr(f"2023-citibike-tripdata/{month}-citibike-tripdata.zip", inner_buf.getvalue())
    outer.writestr("__MACOSX/2023-citibike-tripdata/._202306-citibike-tripdata.zip", b"\x00\x05\x16\x07junk")
    outer.close()
    log(f"  Citi Bike: {len(t):,} trip rows across {t['file_month'].nunique()} monthly files")


# ------------------------------------------------------------------ 311 + subway
def write_311(xw, days):
    out = C.RAW / "nyc311"
    out.mkdir(parents=True, exist_ok=True)
    extra = {"2023-06-06": 110, "2023-06-07": 380, "2023-06-08": 150, "2023-06-09": 30,
             "2023-06-29": 25, "2023-06-30": 10}
    base_desc = ["Air: Odor/Fumes, Vehicle Idling (AD3)", "Air: Smoke, Chimney or vent (AS1)",
                 "Air: Other Air Problem (Use Comments) (AZZ)", "Air: Dust, Construction/Demolition (AE4)"]
    zips = xw["ZCTA"].to_numpy()
    rows, totals, key = [], [], 57_000_000
    for d in days:
        n_base = RNG.poisson(16)
        n_extra = extra.get(d.strftime("%Y-%m-%d"), 0)
        descs = list(RNG.choice(base_desc, size=n_base, p=[0.35, 0.2, 0.3, 0.15]))
        descs += list(RNG.choice(["Air: Smoke, Other (Use Comments) (AA5)",
                                  "Air: Other Air Problem (Use Comments) (AZZ)"], size=n_extra, p=[0.85, 0.15]))
        for desc in descs:
            key += 1
            z = str(RNG.choice(zips))
            ts = d + pd.Timedelta(seconds=int(RNG.integers(0, 86400)))
            rows.append({"unique_key": str(key), "created_date": ts.strftime("%Y-%m-%dT%H:%M:%S.000"),
                         "complaint_type": "Air Quality", "descriptor": desc, "incident_zip": z,
                         "borough": (borough_from_zip(z) or "Unspecified").upper()})
        base_total = 9000 if d.dayofweek < 5 else 7500
        totals.append({"day_start": d.strftime("%Y-%m-%dT00:00:00.000"),
                       "n_requests": str(int(base_total * np.exp(RNG.normal(0, 0.05))) + n_base + n_extra)})
    (out / "air_quality_complaints.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "daily_totals.json").write_text(json.dumps(totals), encoding="utf-8")


def write_subway(days, w):
    out = C.RAW / "mta"
    out.mkdir(parents=True, exist_ok=True)
    smoke = {"2023-06-06": 0.98, "2023-06-07": 0.93, "2023-06-08": 0.96}
    rain_days = set(w.loc[w["precip_in"] > 0, "hour"].dt.normalize())
    rows = []
    for d in days:
        if d.strftime("%Y-%m-%d") in C.HOLIDAYS:
            base = 2.3e6
        else:
            base = {5: 2.6e6, 6: 2.2e6}.get(d.dayofweek, 3.65e6)
        v = base * np.exp(RNG.normal(0, 0.015)) * smoke.get(d.strftime("%Y-%m-%d"), 1.0) * (0.97 if d in rain_days else 1)
        rows.append({"day_start": d.strftime("%Y-%m-%dT00:00:00.000"), "ridership": f"{v:.1f}"})
    (out / "subway_daily.json").write_text(json.dumps(rows), encoding="utf-8")


# ------------------------------------------------------------------ main
def main():
    log("Making synthetic test data (fake, with known effects)")
    C.RAW.mkdir(parents=True, exist_ok=True)
    air_hours = pd.date_range("2023-04-29 00:00", "2023-08-02 23:00", freq="h")
    pm = true_pm25(air_hours)
    write_epa(air_hours, pm)

    # The AQI category riders 'saw': NowCast of the true citywide series.
    seen = pd.Series(aqi_category(pm25_to_aqi(nowcast(pm))), index=air_hours)
    hours = pd.date_range(f"{C.STUDY_START} 00:00", f"{C.STUDY_END} 23:00", freq="h")
    cats = seen.reindex(hours).to_numpy()

    w = make_weather(hours)
    write_weather(w)
    areas, xw = get_geo()
    area_inc = write_income(areas, xw)
    stations = make_stations(areas, area_inc)

    lam, lam0, _ = hourly_lambdas(hours, w, cats)
    truth_change = planted_main_event_change(hours, lam, lam0)
    truth_recovery = planted_recovery(hours, lam, lam0)
    # Days the pipeline will flag as smoke-affected (max NowCast AQI >= threshold), from the true series.
    aqi_seen = pd.Series(pm25_to_aqi(nowcast(pm)), index=air_hours).reindex(hours)
    smoke_days = aqi_seen.groupby(aqi_seen.index.normalize()).max()
    smoke_days = pd.DatetimeIndex(smoke_days[smoke_days >= C.SMOKE_AQI_THRESHOLD].index)
    truth_after = planted_after_week(hours, lam, lam0, smoke_days)
    # Hour-by-hour truth, so the check can compare like with like: the planted effect in
    # exactly the hours the PIPELINE put in each AQI category.
    th = pd.DataFrame({"hour": hours})
    for g in ["member", "casual"]:
        th[f"lam0_{g}"] = sum(lam0[k] for k in lam0 if k[0] == g)
        th[f"lam_{g}"] = sum(lam[k] for k in lam if k[0] == g)
    th.to_csv(C.RAW / "_synthetic_truth_hourly.csv", index=False)
    trips = make_trips(hours, lam, cats, stations)
    trips = add_mess(trips)
    spill = pd.concat([spill_rows(trips, "2023-04-30 23:00", 200), spill_rows(trips, "2023-08-01 00:00", 150)])
    trips = pd.concat([trips, spill], ignore_index=True)
    write_citibike(trips)

    days = pd.date_range(C.STUDY_START, C.STUDY_END, freq="D")
    write_311(xw, days)
    write_subway(days, w)

    counts = pd.Series(cats).value_counts().reindex(AQI_CATEGORIES).fillna(0).astype(int).to_dict()
    truth = {
        "note": "Planted effects in the synthetic data. Real results will differ.",
        "dose_multipliers": DOSE,
        "ebike_exponent": EBIKE_EXPONENT,
        "member_commute_exponent": MEMBER_COMMUTE_EXPONENT,
        "income_slope": INCOME_SLOPE,
        "casual_duration_factor": CASUAL_DURATION_FACTOR,
        "casual_roundtrip_factor": CASUAL_ROUNDTRIP_FACTOR,
        "main_event_change": truth_change,
        "recovered_share": truth_recovery,
        "after_week_change": truth_after,
        "hours_by_category_seen": counts,
    }
    (C.RAW / "_synthetic_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    log("  planted June 6-8 change: " + ", ".join(f"{k} {v * 100:+.1f}%" for k, v in truth_change.items()))


if __name__ == "__main__":
    main()
