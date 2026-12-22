"""
Audit a finished run: is every input complete, is every label what it should be, do the
pieces add up, and did every output get made?

    python -m tests.check_run               # checks the real run (data/ and outputs/)
    SMOKE_SYNTHETIC=1 python -m tests.check_run   # checks the synthetic run

Each line says PASS, WARN (worth a look, not necessarily wrong) or FAIL (something is broken).
"""
import csv
import sys

import numpy as np
import pandas as pd

from src import config as C
from src.utils import aqi_category

results = []


def report(status, name, detail=""):
    results.append(status)
    print(f"  {status:<4}  {name}" + (f": {detail}" if detail else ""))


def check(ok, name, detail="", warn_only=False):
    report("PASS" if ok else ("WARN" if warn_only else "FAIL"), name, detail)


def section(title):
    print(f"\n{title}")


P = C.PROCESSED
EXPECTED_HOURS = len(pd.date_range(f"{C.STUDY_START} 00:00", f"{C.STUDY_END} 23:00", freq="h"))
EXPECTED_DAYS = len(pd.date_range(C.STUDY_START, C.STUDY_END, freq="D"))
# NYC DOT's published monthly Citi Bike trip counts (July = Q3 total minus August and September)
DOT_MONTHLY = {5: 3_453_102, 6: 3_449_924, 7: 11_089_910 - 3_963_028 - 3_469_158}


def main():
    print(f"Checking the {'SYNTHETIC' if C.SYNTHETIC else 'REAL'} run in {C.ROOT}")

    # ------------------------------------------------------------------ raw Citi Bike files
    section("1. Citi Bike raw files")
    files = sorted((C.RAW / "citibike" / "csv").glob("*.csv"))
    check(len(files) > 0, "CSV files found", f"{len(files)} files")
    need = {"ride_id", "rideable_type", "started_at", "ended_at", "start_station_id",
            "start_station_name", "start_lat", "start_lng", "member_casual"}
    bad_header = []
    months = set()
    for f in files:
        with open(f, newline="", encoding="utf-8", errors="replace") as fh:
            header = {h.strip().strip('"') for h in next(csv.reader(fh))}
        if not need <= header:
            bad_header.append(f.name)
        for m in ("202305", "202306", "202307"):
            if m in f.name:
                months.add(m)
    check(not bad_header, "every file has the expected columns",
          "all good" if not bad_header else "missing columns in " + ", ".join(bad_header))
    if not C.SYNTHETIC:
        check(months == {"202305", "202306", "202307"}, "files cover May, June and July",
              ", ".join(sorted(months)) or "no month found in file names")

    funnel = pd.read_csv(C.TAB / "cleaning_funnel.csv")
    raw, kept = int(funnel["rows_left"].iloc[0]), int(funnel["rows_left"].iloc[-1])
    removed = 1 - kept / raw
    check(removed < (0.05 if C.SYNTHETIC else 0.01), "cleaning removed only a small share",
          f"{raw:,} raw -> {kept:,} kept ({removed:.2%} removed)")
    by_file = pd.read_csv(C.TAB / "rows_by_source_file.csv")
    check(int(by_file["rows"].sum()) >= raw, "every file was loaded",
          f"{len(by_file)} files, {int(by_file['rows'].sum()):,} rows")

    # ------------------------------------------------------------------ trip totals
    section("2. Trip totals")
    daily = pd.read_parquet(P / "daily_rides.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    check(len(daily) == EXPECTED_DAYS and daily["all"].notna().all(), "every day has trips",
          f"{len(daily)} of {EXPECTED_DAYS} days")
    low = daily[daily["all"] < 0.4 * daily["all"].median()]
    check(low.empty, "no day is suspiciously low (under 40% of a typical day)",
          "none" if low.empty else ", ".join(f"{d:%b %d} ({n:,.0f})" for d, n in zip(low["date"], low["all"])),
          warn_only=True)
    if not C.SYNTHETIC:
        stats = pd.read_parquet(P / "daily_trip_stats.parquet")
        stats["month"] = pd.to_datetime(stats["day"]).dt.month
        for m, official in DOT_MONTHLY.items():
            mine = stats.loc[stats["month"] == m, "rides"].sum()
            gap = mine / official - 1
            check(abs(gap) < 0.02, f"{pd.Timestamp(2023, m, 1):%B} matches NYC DOT's official count",
                  f"{mine:,.0f} clean trips vs. {official:,} official ({gap:+.1%})")

    # ------------------------------------------------------------------ labels
    section("3. Labels")
    hr = pd.read_parquet(P / "hourly_rides.parquet")
    riders = set(hr["member_casual"].unique())
    bikes = set(hr["rideable_type"].unique())
    check(riders == {"member", "casual"}, "rider types are exactly member and casual", ", ".join(sorted(riders)))
    check(bikes <= {"classic_bike", "electric_bike"}, "bike types are classic_bike and electric_bike",
          ", ".join(sorted(bikes)))
    for parts, name in [(["member", "casual"], "members + casual riders"),
                        (["classic_bike", "electric_bike"], "classic + e-bikes"),
                        (["round_trip", "one_way"], "round trips + one-way trips")]:
        diff = (daily[parts].sum(axis=1) - daily["all"]).abs().max()
        check(diff == 0, f"{name} add up to all trips every day", f"largest gap {diff:,.0f}")
    hours_ok = hr["hour"].dt.minute.eq(0).all() and hr["hour"].between(
        pd.Timestamp(C.STUDY_START), pd.Timestamp(C.STUDY_END) + pd.Timedelta(hours=23)).all()
    check(hours_ok, "every trip hour falls on the hour, inside May 1 to July 31")
    e_share = daily["electric_bike"].sum() / daily["all"].sum()
    check(0.1 < e_share < 0.7, "e-bike share looks plausible", f"{e_share:.0%} of trips", warn_only=True)
    m_share = daily["member"].sum() / daily["all"].sum()
    check(0.5 < m_share < 0.95, "member share looks plausible", f"{m_share:.0%} of trips", warn_only=True)

    # ------------------------------------------------------------------ air quality
    section("4. Air quality")
    air = pd.read_parquet(P / "air_hourly.parquet")
    air["hour"] = pd.to_datetime(air["hour"])
    check(len(air) == EXPECTED_HOURS, "one row for every hour", f"{len(air):,} of {EXPECTED_HOURS:,}")
    check(air["pm25"].notna().all(), "no missing PM2.5 hours", f"{int(air['pm25'].isna().sum())} missing")
    check(air["n_sites"].median() >= 3, "most hours average several monitors",
          f"median {air['n_sites'].median():.0f} monitors an hour")
    recat = air["aqi"].map(aqi_category)
    mism = int((recat != air["aqi_cat"]).sum())
    check(mism == 0, "every AQI category label matches its AQI number", f"{mism} mismatches")
    june7 = air[air["hour"].dt.date == pd.Timestamp(C.PEAK_DAY).date()]
    peak = june7.loc[june7["aqi"].idxmax()]
    check(12 <= peak["hour"].hour <= 21, "June 7 peaks in the afternoon or evening (time zones lined up)",
          f"peak AQI {peak['aqi']:.0f} at {peak['hour']:%H:%M}")
    worst = air.loc[air["aqi"].idxmax()]
    check(worst["hour"].date() == pd.Timestamp(C.PEAK_DAY).date(), "the worst hour of the summer is on June 7",
          f"{worst['hour']:%b %d %H:%M}, AQI {worst['aqi']:.0f}")

    # ------------------------------------------------------------------ weather
    section("5. Weather")
    w = pd.read_parquet(P / "weather_hourly.parquet")
    check(len(w) == EXPECTED_HOURS and w[["temp_f", "rh", "precip_in", "wind_mph"]].notna().all().all(),
          "one complete row for every hour", f"{len(w):,} of {EXPECTED_HOURS:,}")
    check(w["temp_f"].between(35, 105).all(), "temperatures in a believable range",
          f"{w['temp_f'].min():.0f} to {w['temp_f'].max():.0f} °F")
    check(w["rh"].between(0, 100).all(), "humidity between 0 and 100%",
          f"{w['rh'].min():.0f} to {w['rh'].max():.0f}%")
    check((w["precip_in"] >= 0).all() and w["precip_in"].max() < 4, "rain amounts believable",
          f"wettest hour {w['precip_in'].max():.2f} in")
    check(w["wind_mph"].between(0, 60).all(), "wind speeds believable", f"up to {w['wind_mph'].max():.0f} mph")

    # ------------------------------------------------------------------ calendar and smoke days
    section("6. Calendar and smoke days")
    di = pd.read_parquet(P / "day_info.parquet")
    di["date"] = pd.to_datetime(di["date"])
    main_days = pd.to_datetime(C.MAIN_EVENT_DAYS)
    check(di.loc[di["date"].isin(main_days), "smoke_affected"].all(), "June 6-8 are flagged smoke-affected")
    check(set(di.loc[di["main_event"], "date"]) == set(main_days), "the main event is exactly June 6-8")
    hol = set(di.loc[di["holiday"], "date"].dt.strftime("%Y-%m-%d"))
    check(hol == set(C.HOLIDAYS), "holidays flagged: Memorial Day, Juneteenth, July 4", ", ".join(sorted(hol)))
    check(di["dow"].iloc[0] == pd.Timestamp(C.STUDY_START).dayofweek, "weekday numbering lines up",
          f"{pd.Timestamp(C.STUDY_START):%A} = {di['dow'].iloc[0]}")

    # ------------------------------------------------------------------ context data
    section("7. Subway, 311 and income")
    sub = pd.read_parquet(P / "subway_daily.parquet")
    check(len(sub) == EXPECTED_DAYS and (sub["subway_ridership"] > 0).all(), "subway: every day present",
          f"{len(sub)} days, median {sub['subway_ridership'].median():,.0f} entries")
    c311 = pd.read_parquet(P / "complaints_daily.parquet")
    check(len(c311) == EXPECTED_DAYS, "311: every day present", f"{len(c311)} days")
    inc_path = P / "area_income.parquet"
    if inc_path.exists():
        inc = pd.read_parquet(inc_path)
        ok = inc["median_income"].dropna().between(10_000, 300_000).all()
        check(ok and len(inc) > 150, "income: NYC neighborhoods with believable incomes",
              f"{len(inc)} areas, ${inc['median_income'].min():,.0f} to ${inc['median_income'].max():,.0f}")
    else:
        report("WARN", "income file missing", "the neighborhood comparison was skipped")
    geo = pd.read_parquet(P / "stations_geo.parquet")
    placed = geo["modzcta"].notna().mean()
    check(placed > 0.9, "stations placed in a neighborhood", f"{placed:.0%} of {len(geo):,} stations")

    # ------------------------------------------------------------------ model
    section("8. Model")
    cf = pd.read_parquet(P / "counterfactual_hourly.parquet")
    cf["date"] = pd.to_datetime(cf["date"])
    a = cf[cf["series"] == "all"].merge(di[["date", "smoke_affected"]], on="date")
    normal = a[~a["smoke_affected"]]
    ratio = normal["rides"].sum() / normal["expected"].sum() - 1
    check(abs(ratio) < 0.02, "on normal days the model's total matches actual trips", f"{ratio:+.2%}")
    dgap = normal.groupby("date")[["rides", "expected"]].sum()
    typical = (dgap["rides"] / dgap["expected"] - 1).abs().median()
    check(typical < 0.08, "a typical normal day is predicted closely", f"median miss {typical:.1%}")

    # ------------------------------------------------------------------ outputs
    section("9. Outputs")
    figs = sorted(C.FIG.glob("fig*.png"))
    check(len(figs) == 9, "all 9 figures made", ", ".join(f.name[:5] for f in figs))
    for t in ["level1_main_event_total", "level2_dose_response", "level3_groups", "robustness_placebo",
              "consumer_lost_or_postponed"]:
        check((C.TAB / f"{t}.csv").exists(), f"table {t}.csv exists")
    check((C.OUT / "results_summary.md").exists(), "results_summary.md exists")
    readme = (C.ROOT / "README.md").read_text(encoding="utf-8")
    missing_imgs = [ln.split("](")[1].split(")")[0] for ln in readme.splitlines()
                    if ln.startswith("![") and not (C.ROOT / ln.split("](")[1].split(")")[0]).exists()]
    if not C.SYNTHETIC:
        check(not missing_imgs, "every chart the README shows exists",
              "all found" if not missing_imgs else "missing: " + ", ".join(missing_imgs))

    # ------------------------------------------------------------------ summary
    n_fail, n_warn = results.count("FAIL"), results.count("WARN")
    print(f"\n{results.count('PASS')} passed, {n_warn} warnings, {n_fail} failed")
    if n_fail:
        print("Something is broken: fix every FAIL before using the results.")
    elif n_warn:
        print("Everything works. Look at each WARN to make sure it has an explanation.")
    else:
        print("Everything checks out.")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
