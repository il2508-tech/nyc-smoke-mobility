"""
Step 4: build the analysis panel, one row per hour (and per rider series), with rides,
air quality, weather and calendar features side by side. Every model reads this file.
"""
import numpy as np
import pandas as pd

from . import config as C
from .utils import ensure_dirs, log, save_table, study_hours


def series_counts(hr):
    """Hourly ride counts for each series: all riders, members, casual, classic, e-bike."""
    grid = study_hours()
    out = {}
    out["all"] = hr.groupby("hour")["rides"].sum()
    for g in ["member", "casual"]:
        out[g] = hr[hr["member_casual"] == g].groupby("hour")["rides"].sum()
    for b in ["classic_bike", "electric_bike"]:
        out[b] = hr[hr["rideable_type"] == b].groupby("hour")["rides"].sum()
    # A round trip starts and ends at the same station: a common sign of a leisure ride.
    out["round_trip"] = hr.groupby("hour")["round_trips"].sum()
    out["one_way"] = out["all"] - out["round_trip"].reindex(out["all"].index, fill_value=0)
    frames = []
    for name, s in out.items():
        s = s.reindex(grid, fill_value=0)
        frames.append(pd.DataFrame({"hour": grid, "series": name, "rides": s.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def calendar_features(hours):
    f = pd.DataFrame({"hour": hours})
    f["date"] = f["hour"].dt.normalize()
    f["hod"] = f["hour"].dt.hour
    f["dow"] = f["hour"].dt.dayofweek                      # 0 = Monday
    f["holiday"] = f["date"].isin(pd.to_datetime(C.HOLIDAYS)).astype(float)
    # Holidays run on a Sunday-like rhythm, so they borrow Sunday's hour-of-week profile.
    f["dow_eff"] = np.where(f["holiday"] == 1, 6, f["dow"])
    f["how"] = f["dow_eff"] * 24 + f["hod"]                # hour of week, 0..167
    f["weekend"] = (f["dow_eff"] >= 5).astype(float)
    f["day_index"] = (f["date"] - pd.Timestamp(C.STUDY_START)).dt.days
    f["school_day"] = ((f["date"] <= pd.Timestamp(C.SCHOOL_LAST_DAY)) & (f["dow"] < 5)
                       & ~f["date"].isin(pd.to_datetime(C.NO_IN_PERSON_SCHOOL))).astype(float)
    f["commute_hour"] = ((f["dow_eff"] < 5) & f["hod"].isin(C.COMMUTE_HOURS)).astype(float)
    return f


def main():
    ensure_dirs()
    log("Building the hourly panel")
    hr = pd.read_parquet(C.PROCESSED / "hourly_rides.parquet")
    hr["hour"] = pd.to_datetime(hr["hour"])
    air = pd.read_parquet(C.PROCESSED / "air_hourly.parquet")
    weather = pd.read_parquet(C.PROCESSED / "weather_hourly.parquet")

    hours = study_hours()
    base = calendar_features(hours)
    base = base.merge(air[["hour", "pm25", "nowcast", "aqi", "aqi_cat", "n_sites"]], on="hour", how="left")
    base = base.merge(weather[["hour", "temp_f", "rh", "precip_in", "precip_mm", "wind_mph", "rain_flag"]],
                      on="hour", how="left")
    base["precip_mm_lag1"] = base["precip_mm"].shift(1).fillna(0.0)

    # ------------------------------------------------------------ one row per day
    daytime = base[(base["hod"] >= 7) & (base["hod"] <= 22)]
    day = (base.groupby("date").agg(pm25_mean=("pm25", "mean"), max_aqi=("aqi", "max"),
                                    temp_mean_f=("temp_f", "mean"), holiday=("holiday", "max"),
                                    dow=("dow", "first"), school_day=("school_day", "max"))
           .join(daytime.groupby("date")["precip_in"].sum().rename("daytime_precip_in"))
           .reset_index())
    day["holiday"] = day["holiday"].astype(bool)
    day["smoke_affected"] = day["max_aqi"].fillna(0) >= C.SMOKE_AQI_THRESHOLD
    day["main_event"] = day["date"].isin(pd.to_datetime(C.MAIN_EVENT_DAYS))
    # Main event days always count as affected, even if a monitor gap hid the peak.
    day["smoke_affected"] = day["smoke_affected"] | day["main_event"]
    day.to_parquet(C.PROCESSED / "day_info.parquet", index=False)
    affected = day[day["smoke_affected"]]
    save_table(affected.assign(date=affected["date"].dt.strftime("%Y-%m-%d")), "smoke_affected_days")
    for _, r in affected.iterrows():
        log(f"  smoke-affected: {r['date']:%a %b %d}  max AQI {r['max_aqi']:.0f}  mean PM2.5 {r['pm25_mean']:.1f}")

    base = base.merge(day[["date", "smoke_affected", "main_event"]], on="date", how="left")

    panel = series_counts(hr).merge(base, on="hour", how="left")
    panel.to_parquet(C.PROCESSED / "panel_hourly.parquet", index=False)

    daily = (panel.groupby(["date", "series"])["rides"].sum().unstack("series").reset_index())
    daily.to_parquet(C.PROCESSED / "daily_rides.parquet", index=False)
    log(f"  panel: {len(panel):,} rows ({panel['series'].nunique()} series x {len(hours):,} hours)")


if __name__ == "__main__":
    main()
