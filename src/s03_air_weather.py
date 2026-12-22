"""
Step 2: turn EPA monitor readings and weather (Open-Meteo, or NOAA as a backup) into one clean
hourly series each.

The time-zone trap: EPA files give 'Date Local' / 'Time Local' in local STANDARD time all
year (no daylight saving), but Citi Bike timestamps are New York clock time, which is an
hour later in summer. If you join on 'Time Local', every pollution reading lands one hour
off. We use the GMT columns instead and convert them to New York clock time ourselves.
"""
import json
import zipfile

import numpy as np
import pandas as pd

from . import config as C
from .utils import AQI_CATEGORIES, aqi_category, ensure_dirs, log, nowcast, pm25_to_aqi, save_table

NYC_COUNTIES = {"005": "Bronx", "047": "Brooklyn", "061": "Manhattan", "081": "Queens", "085": "Staten Island"}
EPA_COLS = ["State Code", "County Code", "Site Num", "Parameter Code", "POC", "Latitude", "Longitude",
            "Date GMT", "Time GMT", "Sample Measurement", "Units of Measure"]


def read_epa_zip(path, t0, t1):
    """Stream one national EPA file and keep only NYC rows inside the window."""
    frames = []
    with zipfile.ZipFile(path) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(member) as fh:
            for chunk in pd.read_csv(fh, usecols=EPA_COLS, dtype=str, chunksize=500_000):
                state = chunk["State Code"].str.strip().str.zfill(2)
                county = chunk["County Code"].str.strip().str.zfill(3)
                keep = (state == "36") & county.isin(NYC_COUNTIES.keys())
                if keep.any():
                    part = chunk[keep].copy()
                    part["county"] = county[keep]
                    part["site"] = "36-" + part["county"] + "-" + part["Site Num"].str.strip().str.zfill(4)
                    frames.append(part)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    utc = pd.to_datetime(df["Date GMT"] + " " + df["Time GMT"], format="%Y-%m-%d %H:%M", utc=True)
    df["hour"] = utc.dt.tz_convert(C.TIMEZONE).dt.tz_localize(None)
    df["pm25"] = pd.to_numeric(df["Sample Measurement"], errors="coerce")
    df = df[(df["hour"] >= t0) & (df["hour"] <= t1)]
    return df[["site", "county", "Parameter Code", "POC", "Latitude", "Longitude", "hour", "pm25"]]


def build_air():
    files = sorted((C.RAW / "epa").glob("hourly_*_2023.zip"))
    if not files:
        raise FileNotFoundError("No EPA hourly files in data/raw/epa. Run the download step first.")
    # Start 12 hours early so the NowCast (a 12-hour average) is complete from the first hour.
    t0 = pd.Timestamp(C.STUDY_START) - pd.Timedelta(hours=12)
    t1 = pd.Timestamp(f"{C.STUDY_END} 23:00")
    df = pd.concat([read_epa_zip(f, t0, t1) for f in files], ignore_index=True)
    log(f"  {len(df):,} NYC monitor-hours from {df['site'].nunique()} sites")

    notes = {"monitor_hours": len(df), "sites": int(df["site"].nunique()),
             "missing_values": int(df["pm25"].isna().sum()),
             "negative_values_set_to_zero": int((df["pm25"] < 0).sum()),
             "implausible_values_removed": int((df["pm25"] > C.PM_MAX_PLAUSIBLE).sum())}
    # Continuous monitors can dip slightly below zero in clean air (instrument noise).
    df.loc[df["pm25"] < 0, "pm25"] = 0.0
    df.loc[df["pm25"] > C.PM_MAX_PLAUSIBLE, "pm25"] = np.nan

    sites = (df.groupby(["site", "county"]).agg(lat=("Latitude", "first"), lng=("Longitude", "first"),
                                                 hours=("pm25", "count"),
                                                 parameters=("Parameter Code", lambda s: ",".join(sorted(set(s)))))
             .reset_index())
    sites["borough"] = sites["county"].map(NYC_COUNTIES)
    save_table(sites, "air_monitor_sites")

    # One value per site-hour (a site can run two instruments), then the citywide MEDIAN
    # across sites, which one bad monitor cannot drag around.
    site_hour = df.groupby(["site", "hour"], as_index=False)["pm25"].mean()
    city = site_hour.groupby("hour")["pm25"].agg(pm25="median", pm25_mean="mean", n_sites="count")
    grid = pd.date_range(t0, t1, freq="h")
    city = city.reindex(grid)
    city.index.name = "hour"
    city["n_sites"] = city["n_sites"].fillna(0).astype(int)
    thin = city["n_sites"] < C.MIN_SITES_PER_HOUR
    notes["hours_with_too_few_sites"] = int(thin.sum())
    city.loc[thin, ["pm25", "pm25_mean"]] = np.nan
    before = city["pm25"].isna().sum()
    city["pm25"] = city["pm25"].interpolate(limit=C.MAX_GAP_HOURS, limit_area="inside")
    notes["hours_filled_by_interpolation"] = int(before - city["pm25"].isna().sum())
    notes["hours_still_missing"] = int(city.loc[C.STUDY_START:, "pm25"].isna().sum())

    city["nowcast"] = nowcast(city["pm25"].to_numpy())
    city["aqi"] = pm25_to_aqi(city["nowcast"])
    city["aqi_cat"] = aqi_category(city["aqi"])
    city = city.loc[C.STUDY_START:].reset_index()
    city.to_parquet(C.PROCESSED / "air_hourly.parquet", index=False)

    counts = city["aqi_cat"].value_counts().reindex(AQI_CATEGORIES).fillna(0).astype(int)
    for cat, n in counts.items():
        log(f"    {cat:<32} {n:>5} hours")
    pd.Series(notes).to_frame("value").to_csv(C.TAB / "air_quality_notes.csv")
    return city


def _isd_value(col, scale=10.0):
    """NOAA fields look like '+0217,1': a number in tenths, then a quality code.
    9999 means missing; quality codes 3 and 7 mean the reading failed NOAA's checks."""
    parts = col.fillna("").str.split(",", expand=True)
    val = pd.to_numeric(parts[0], errors="coerce")
    bad = (val.abs() == 9999) | parts[1].isin(["3", "7"])
    return (val / scale).mask(bad)


def read_noaa_isd(path):
    """NOAA hourly observations (Central Park) -> temp_f, rh, precip_in, wind_mph by New York hour.

    Only routine hourly reports (FM-15, taken at about :51 past each hour) are used. Times are UTC,
    so they are converted to New York clock time and rounded to the nearest hour, so a 2:51 pm
    reading becomes 3 pm. That matches Open-Meteo, whose 3 pm value is the temperature at 3 pm
    and the rain that fell in the hour before.
    """
    want = ["DATE", "REPORT_TYPE", "TMP", "DEW", "WND", "AA1"]
    d = pd.read_csv(path, dtype=str, usecols=lambda c: c in want, low_memory=False)
    if not {"DATE", "REPORT_TYPE", "TMP"} <= set(d.columns):
        raise ValueError(f"{path.name} is not a NOAA data file. Delete it and rerun the download step.")
    d = d[d["REPORT_TYPE"].str.strip() == "FM-15"].copy()
    d["hour"] = (pd.to_datetime(d["DATE"]).dt.tz_localize("UTC").dt.tz_convert(C.TIMEZONE)
                 .dt.tz_localize(None).dt.round("h"))
    t_c, dew_c = _isd_value(d["TMP"]), _isd_value(d["DEW"])
    wnd = d["WND"].fillna("").str.split(",", expand=True)
    speed = pd.to_numeric(wnd[3], errors="coerce")
    wind_ms = (speed / 10).mask((speed == 9999) | wnd[4].isin(["3", "7"]))
    if "AA1" in d:  # rain gauge: hours covered, then depth in tenths of a mm
        aa = d["AA1"].fillna("").str.split(",", expand=True).reindex(columns=range(4))
        depth = pd.to_numeric(aa[1], errors="coerce")
        ok = (aa[0] == "01") & (depth != 9999) & ~aa[3].isin(["3", "7"])
        precip_mm = (depth / 10).where(ok)
    else:
        precip_mm = pd.Series(np.nan, index=d.index)
    # relative humidity from temperature and dew point (Magnus formula)
    a, b = 17.625, 243.04
    rh = 100 * np.exp(a * dew_c / (b + dew_c)) / np.exp(a * t_c / (b + t_c))
    obs = pd.DataFrame({"hour": d["hour"], "temp_f": t_c * 9 / 5 + 32, "rh": rh.clip(0, 100),
                        "wind_mph": wind_ms * 2.23694, "precip_in": precip_mm / 25.4})
    h = obs.groupby("hour").agg(temp_f=("temp_f", "mean"), rh=("rh", "mean"),
                                wind_mph=("wind_mph", "mean"), precip_in=("precip_in", "max"))
    h = h[(h.index >= pd.Timestamp(C.STUDY_START)) & (h.index < pd.Timestamp(C.STUDY_END) + pd.Timedelta(days=1))]
    if len(h) < 1800:  # the window has 2,208 hours; far fewer means the file is incomplete
        raise ValueError(f"{path.name} has only {len(h)} hourly reports in the study window.")
    no_gauge = int(h["precip_in"].isna().sum())
    h["precip_in"] = h["precip_in"].fillna(0.0)  # no rain report in an hourly record means no rain
    log(f"  NOAA station: {len(h):,} hours with reports in the study window; {no_gauge} hours without a rain report set to 0")
    return h


def build_weather():
    meteo = C.RAW / "weather" / "open_meteo_hourly.json"
    noaa = C.RAW / "weather" / "noaa_central_park_2023.csv"
    if meteo.exists():
        w = json.loads(meteo.read_text(encoding="utf-8"))
        h = pd.DataFrame(w["hourly"]).rename(columns={
            "temperature_2m": "temp_f", "relative_humidity_2m": "rh",
            "precipitation": "precip_in", "wind_speed_10m": "wind_mph"})
        h["hour"] = pd.to_datetime(h["time"])
        h = h.drop(columns="time").drop_duplicates("hour").set_index("hour")
        source = "Open-Meteo"
    elif noaa.exists():
        h = read_noaa_isd(noaa)
        source = "NOAA Central Park station"
    else:
        raise FileNotFoundError(f"No weather file in {meteo.parent}. Run the download step first.")
    h = h[["temp_f", "rh", "precip_in", "wind_mph"]].reindex(
        pd.date_range(f"{C.STUDY_START} 00:00", f"{C.STUDY_END} 23:00", freq="h"))
    h.index.name = "hour"
    missing = int(h["temp_f"].isna().sum())
    h = h.interpolate(limit_direction="both")
    h["precip_mm"] = h["precip_in"] * 25.4
    h["rain_flag"] = (h["precip_in"] >= 0.01).astype(float)
    h = h.reset_index()
    h.to_parquet(C.PROCESSED / "weather_hourly.parquet", index=False)
    log(f"  weather ({source}): {len(h):,} hours ({missing} filled), {int(h['rain_flag'].sum())} rainy hours")
    return h


def main():
    ensure_dirs()
    log("Air quality: EPA monitors -> citywide hourly PM2.5, NowCast and AQI")
    build_air()
    log("Weather")
    build_weather()


if __name__ == "__main__":
    main()
