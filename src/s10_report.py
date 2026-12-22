"""
Step 6: write every number into one Markdown file, export tidy files for Tableau, and fill
in the README template with your real results.
"""
import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from .utils import AQI_SHORT, ensure_dirs, fmt_int, fmt_pct, load_json, log


def read(name):
    p = C.TAB / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def md_table(df, cols, headers, fmts):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c, f in zip(cols, fmts)) + " |")
    return "\n".join(lines)


def ci(lo, hi):
    return f"{fmt_pct(lo)} to {fmt_pct(hi)}"


# ---------------------------------------------------------------- Tableau
def export_tableau():
    preds = pd.read_parquet(C.PROCESSED / "counterfactual_hourly.parquet")
    panel = pd.read_parquet(C.PROCESSED / "panel_hourly.parquet")
    hourly = preds.merge(panel[["hour", "series", "pm25", "aqi", "temp_f", "precip_in", "smoke_affected"]],
                         on=["hour", "series"], how="left")
    hourly.to_csv(C.TABLEAU / "hourly_actual_vs_expected.csv", index=False)

    daily = (preds.groupby(["date", "series"])[["rides", "expected"]].sum().reset_index())
    daily["change_vs_expected"] = daily["rides"] / daily["expected"] - 1
    day_info = pd.read_parquet(C.PROCESSED / "day_info.parquet")
    daily = daily.merge(day_info[["date", "pm25_mean", "max_aqi", "smoke_affected", "daytime_precip_in"]], on="date")
    for extra in ["complaints_daily", "subway_daily"]:
        p = C.PROCESSED / f"{extra}.parquet"
        if p.exists():
            daily = daily.merge(pd.read_parquet(p), on="date", how="left")
    daily.to_csv(C.TABLEAU / "daily_actual_vs_expected.csv", index=False)

    for name in ["level2_dose_response", "level3_groups", "level3_bike_vs_subway", "consumer_sensitivity",
                 "consumer_lost_or_postponed", "consumer_segments"]:
        src = C.TAB / f"{name}.csv"
        if src.exists():
            shutil.copy(src, C.TABLEAU / f"{name}.csv")

    # A map file Tableau opens directly: neighborhood polygons with their peak-day change.
    geo = C.RAW / "geo" / "MODZCTA_2010_WGS1984.geo.json"
    areas = read("level3_neighborhoods_peak_day")
    if geo.exists() and areas is not None:
        g = json.loads(geo.read_text(encoding="utf-8"))
        a = areas.assign(modzcta=areas["modzcta"].astype(str)).set_index("modzcta")
        feats = []
        for f in g["features"]:
            mz = str(f["properties"].get("MODZCTA"))
            props = {"modzcta": mz, "label": f["properties"].get("label")}
            if mz in a.index:
                r = a.loc[mz]
                props.update({"change": float(r["change"]), "normal_rides": float(r["normal_rides"]),
                              "event_rides": float(r["event_rides"]), "median_income": float(r["median_income"]),
                              "borough": r["borough"]})
            feats.append({"type": "Feature", "geometry": f["geometry"], "properties": props})
        (C.TABLEAU / "neighborhoods_peak_day.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    log(f"  Tableau files in {C.TABLEAU}")


# ---------------------------------------------------------------- synthetic check
def recovery_check():
    truth_path = C.RAW / "_synthetic_truth.json"
    if not truth_path.exists():
        return None, None
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    dose = read("level2_dose_response")
    rows = []
    hourly_path = C.RAW / "_synthetic_truth_hourly.csv"
    if hourly_path.exists():
        # The planted effect averaged over exactly the hours the pipeline put in each category
        # (members react less at commute hours, so their average sits between the two rates).
        th = pd.read_csv(hourly_path, parse_dates=["hour"])
        panel = pd.read_parquet(C.PROCESSED / "panel_hourly.parquet")
        cats = panel[panel["series"] == "all"][["hour", "aqi_cat"]]
        th = th.merge(cats, on="hour")
        for s in ["member", "casual"]:
            eff = th.groupby("aqi_cat").apply(lambda d: d[f"lam_{s}"].sum() / d[f"lam0_{s}"].sum(),
                                              include_groups=False)
            for cat, ratio in eff.items():
                est = dose[(dose["series"] == s) & (dose["category"] == cat)]
                if len(est) and cat != "Good":
                    e = est.iloc[0]
                    rows.append({"what": f"{s}, {AQI_SHORT[cat]}", "planted": ratio - 1, "estimated": e["change"],
                                 "ci_low": e["ci_low"], "ci_high": e["ci_high"]})
        order = {c: i for i, c in enumerate(AQI_SHORT.values())}
        rows.sort(key=lambda r: (r["what"].split(",")[0], order.get(r["what"].split(", ")[1], 0)))
        by_day = read("level1_by_day")
        th["date"] = th["hour"].dt.normalize()
        planted_day = th.groupby("date").apply(
            lambda d: (d["lam_member"].sum() + d["lam_casual"].sum()) / (d["lam0_member"].sum() + d["lam0_casual"].sum()),
            include_groups=False)
        for _, e in by_day[by_day["series"] == "all"].iterrows():
            ratio = planted_day.get(pd.Timestamp(e["date"]))
            if ratio is not None:
                rows.append({"what": f"all, {pd.Timestamp(e['date']):%b %d}", "planted": ratio - 1,
                             "estimated": e["change"], "ci_low": e["ci_low"], "ci_high": e["ci_high"]})
    total = read("level1_main_event_total")
    for s, planted in truth["main_event_change"].items():
        e = total[total["series"] == s]
        if len(e):
            e = e.iloc[0]
            rows.append({"what": f"{s}, June 6-8 total", "planted": planted, "estimated": e["change"],
                         "ci_low": e["ci_low"], "ci_high": e["ci_high"]})
    reb = read("consumer_lost_or_postponed")
    if reb is not None and "after_week_change" in truth:
        for s, planted in truth["after_week_change"].items():
            e = reb[reb["segment"] == s]
            if len(e):
                e = e.iloc[0]
                rows.append({"what": f"{s}, week after the smoke", "planted": planted,
                             "estimated": e["after_week_change"], "ci_low": e["after_ci_low"],
                             "ci_high": e["after_ci_high"]})
    rec = pd.DataFrame(rows)
    rec["inside_interval"] = (rec["planted"] >= rec["ci_low"]) & (rec["planted"] <= rec["ci_high"])
    rec.to_csv(C.TAB / "synthetic_recovery.csv", index=False)
    return rec, truth


# ---------------------------------------------------------------- the summary
def build_summary():
    L = []
    mode = "SYNTHETIC TEST DATA (fake, for checking the code)" if C.SYNTHETIC else "Real data"
    L += [f"# Results summary", "", f"*{mode}. Generated {datetime.now():%Y-%m-%d %H:%M}.*", ""]

    funnel = read("cleaning_funnel")
    quality = read("trip_quality")
    affected = read("smoke_affected_days")
    L += ["## Data", ""]
    if funnel is not None:
        L += [md_table(funnel, ["step", "rows_left", "rows_removed"], ["Cleaning step", "Rows left", "Removed"],
                       [str, fmt_int, fmt_int]), ""]
    if quality is not None:
        q = quality.iloc[0]
        L += [f"- Clean trips: {fmt_int(q['clean_trips'])} from {fmt_int(q['stations'])} stations; "
              f"{fmt_pct(q['share_casual'], signed=False)} casual, {fmt_pct(q['share_ebike'], signed=False)} e-bike, "
              f"{fmt_pct(q['share_no_start_station'], 1, signed=False)} with no start station.", ""]
    if affected is not None:
        L += ["Smoke-affected days found in the air data (any hour at AQI 101 or worse):", "",
              md_table(affected, ["date", "max_aqi", "pm25_mean"], ["Date", "Worst hourly AQI", "Mean PM2.5 (µg/m³)"],
                       [str, lambda v: f"{v:.0f}", lambda v: f"{v:.1f}"]), ""]

    total = read("level1_main_event_total")
    by_day = read("level1_by_day")
    simple = read("level1_simple_comparison")
    fit = read("level1_model_fit")
    L += ["## Level 1: how big was the drop?", ""]
    if total is not None:
        t = total.set_index("series")
        L += [f"- **All riders, June 6–8:** {fmt_pct(t.loc['all', 'change'], 1)} vs. normal "
              f"(95% interval {ci(t.loc['all', 'ci_low'], t.loc['all', 'ci_high'])}), about "
              f"{fmt_int(t.loc['all', 'rides_missing'])} fewer trips than expected.", ""]
        L += [md_table(total.assign(label=total["series"].map(C.SERIES_LABELS)),
                       ["label", "actual", "expected", "change", "ci_low", "ci_high"],
                       ["Series", "Actual trips", "Expected", "Change", "95% low", "95% high"],
                       [str, fmt_int, fmt_int, lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1),
                        lambda v: fmt_pct(v, 1)]), ""]
    if by_day is not None:
        b = by_day[by_day["series"] == "all"]
        L += ["Every smoke-affected day, all riders:", "",
              md_table(b, ["date", "weekday", "max_aqi", "change", "ci_low", "ci_high"],
                       ["Date", "Day", "Worst AQI", "Change", "95% low", "95% high"],
                       [str, str, lambda v: f"{v:.0f}", lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1),
                        lambda v: fmt_pct(v, 1)]), ""]
    if simple is not None:
        s = simple[simple["series"] == "all"]
        L += ["Simple check (same weekday 1 and 2 weeks before and after):", "",
              md_table(s, ["date", "change", "comparison_days"], ["Date", "Change", "Compared with"],
                       [str, lambda v: fmt_pct(v, 1), str]), ""]
    if fit is not None:
        f = fit[fit["series"] == "all"].iloc[0]
        L += [f"- On normal days the model's daily total is typically off by {fmt_pct(f['typical_daily_error'], 1, False)}.", ""]

    dose = read("level2_dose_response")
    dbl = read("level2_per_doubling")
    L += ["## Level 2: dose-response", ""]
    if dose is not None:
        w = dose.pivot(index="category", columns="series", values="change")
        order = [c for c in dose["category"].unique()]
        w = w.reindex(order).reset_index()
        n = dose[dose["series"] == "all"].set_index("category")[["n_hours", "n_days"]]
        w = w.join(n, on="category")
        L += [md_table(w, ["category", "member", "casual", "all", "n_hours", "n_days"],
                       ["AQI category", "Members", "Casual", "All", "Hours", "Days"],
                       [lambda v: AQI_SHORT.get(v, v), lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1),
                        lambda v: fmt_pct(v, 1), fmt_int, fmt_int]), ""]
    if dbl is not None:
        d = dbl.set_index("series")
        L += [f"- Each doubling of PM2.5: members {fmt_pct(d.loc['member', 'change'], 1)}, "
              f"casual {fmt_pct(d.loc['casual', 'change'], 1)}.", ""]

    groups = read("level3_groups")
    diffs = read("level3_differences")
    trips = read("level3_trip_characteristics")
    nb = load_json("level3_summary", {})
    modes = read("level3_bike_vs_subway")
    boros = read("level3_boroughs_peak_day")
    L += ["## Level 3: who changed?", ""]
    if groups is not None:
        L += [md_table(groups, ["group", "change", "ci_low", "ci_high"], ["Group (June 6–8)", "Change", "95% low", "95% high"],
                       [str, lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1)]), ""]
    if diffs is not None:
        L += [md_table(diffs, ["comparison", "difference", "ci_low", "ci_high"],
                       ["Paired difference", "Points", "95% low", "95% high"],
                       [str, lambda v: f"{v * 100:+.1f}", lambda v: f"{v * 100:+.1f}", lambda v: f"{v * 100:+.1f}"]), ""]
    if trips is not None and len(trips):
        L += ["Trip length and round trips on smoke days vs. comparison days:", "",
              md_table(trips, ["date", "rider_type", "median_minutes", "median_minutes_normal", "minutes_change",
                               "round_trip_points"],
                       ["Date", "Riders", "Median min", "Normal", "Change", "Round-trip share change (pts)"],
                       [str, str, lambda v: f"{v:.1f}", lambda v: f"{v:.1f}", lambda v: fmt_pct(v, 0),
                        lambda v: f"{v * 100:+.1f}"]), ""]
    if "neighborhoods" in nb:
        r = nb["neighborhoods"]["peak_day"]
        L += [f"- **Neighborhoods ({r['areas']} areas, peak day):** at the 25th-percentile income "
              f"(${r['income_p25']:,.0f}) trips changed {fmt_pct(r['change_at_p25'])}; at the 75th "
              f"(${r['income_p75']:,.0f}) {fmt_pct(r['change_at_p75'])}. Each doubling of income moves the log "
              f"ratio by {r['slope_per_doubling_income']:+.3f} (95% {r['slope_ci'][0]:+.3f} to {r['slope_ci'][1]:+.3f}); "
              f"with a member-share control {r['slope_with_member_share_control']:+.3f}.", ""]
    if boros is not None:
        L += [md_table(boros, ["borough", "event_rides", "normal_rides", "change"],
                       ["Borough", "Peak-day trips", "Normal", "Change"], [str, fmt_int, fmt_int, lambda v: fmt_pct(v, 0)]), ""]
    if modes is not None:
        cols = ["date", "citibike_change"] + (["subway_change"] if "subway_change" in modes.columns else [])
        heads = ["Date", "Citi Bike"] + (["Subway"] if "subway_change" in modes.columns else [])
        L += ["Bikes vs. subway (same-weekday comparison):", "",
              md_table(modes, cols, heads, [str] + [lambda v: fmt_pct(v, 0)] * (len(cols) - 1)), ""]
    if "complaints" in nb:
        c = nb["complaints"]
        L += [f"- 311 air-quality complaints peaked at {c['peak']:,} on {c['peak_day']} (normal day: {c['normal_median']:.0f}).", ""]

    sens = read("consumer_sensitivity")
    reb = read("consumer_lost_or_postponed")
    segs = read("consumer_segments")
    shift = read("consumer_time_of_day")
    cons = load_json("consumer_summary", {})
    if reb is not None:
        L += ["## Consumer-behavior lens", ""]
        L += ["Lost or postponed? Clean-air days in the week after the smoke, vs. expected (above zero = "
              "pent-up demand), and the share of June 6–8 losses made up by " + C.REBOUND_END + " (noisy):", "",
              md_table(reb, ["label", "after_week_change", "after_ci_low", "after_ci_high", "trips_lost_june_6_8",
                             "recovered_share", "ci_low", "ci_high"],
                       ["Segment", "Week after", "95% low", "95% high", "Lost June 6–8", "Made up", "95% low",
                        "95% high"],
                       [str, lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1), fmt_int,
                        lambda v: fmt_pct(v, 0), lambda v: fmt_pct(v, 0), lambda v: fmt_pct(v, 0)]), ""]
    if segs is not None:
        L += [md_table(segs, ["label", "change", "ci_low", "ci_high"], ["Segment (June 6–8)", "Change", "95% low", "95% high"],
                       [str, lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1)]), ""]
        g = cons.get("round_minus_one_way")
        if g:
            pts = lambda v: f"{v * 100:+.1f}".replace("-", "−")
            L += [f"- Round trips minus one-way trips: {pts(g['difference'])} points "
                  f"(95% {pts(g['ci_low'])} to {pts(g['ci_high'])}).", ""]
    if sens is not None:
        L += ["Sensitivity (change in hourly trips per doubling of PM2.5):", "",
              md_table(sens.sort_values("change"), ["label", "change", "ci_low", "ci_high"],
                       ["Segment", "Per doubling", "95% low", "95% high"],
                       [str, lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1)]), ""]
    if shift is not None:
        L += [f"Time of day on {C.PEAK_DAY}:", "",
              md_table(shift, ["segment", "day_part", "change", "mean_aqi"], ["Riders", "Part of day", "Change", "Mean AQI"],
                       [str, str, lambda v: fmt_pct(v, 0), lambda v: f"{v:.0f}"]), ""]

    placebo = read("robustness_placebo")
    specs = read("robustness_specifications")
    L += ["## Robustness", ""]
    if placebo is not None and len(placebo):
        pa = placebo[placebo["series"] == "all"]["change"]
        L += [f"- Placebo weeks ({placebo['placebo_start'].nunique()}): the method reports {fmt_pct(pa.min(), 1)} "
              f"to {fmt_pct(pa.max(), 1)} for all riders on ordinary weeks.", ""]
    if specs is not None:
        L += [md_table(specs, ["specification", "change", "difference_from_main"], ["Specification", "June 6–8 change", "vs. main"],
                       [str, lambda v: fmt_pct(v, 1), lambda v: f"{v * 100:+.1f} pts"]), ""]

    rec, truth = recovery_check()
    if rec is not None:
        hits = int(rec["inside_interval"].sum())
        L += ["## Synthetic check: planted vs. recovered", "",
              f"The test data has known effects planted in it. {hits} of {len(rec)} planted values fall inside "
              "the method's 95% interval.", "",
              md_table(rec, ["what", "planted", "estimated", "ci_low", "ci_high", "inside_interval"],
                       ["Effect", "Planted", "Estimated", "95% low", "95% high", "Inside?"],
                       [str, lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1), lambda v: fmt_pct(v, 1),
                        lambda v: fmt_pct(v, 1), lambda v: "yes" if v else "no"]), ""]
    text = "\n".join(L)
    (C.OUT / "results_summary.md").write_text(text, encoding="utf-8")
    log(f"  wrote {C.OUT / 'results_summary.md'}")
    return text


def after_week(seg):
    reb = read("consumer_lost_or_postponed")
    if reb is None or seg not in set(reb["segment"]):
        return "n/a"
    r = reb.set_index("segment").loc[seg]
    return f"{fmt_pct(r['after_week_change'], 1)} (95% interval {ci(r['after_ci_low'], r['after_ci_high'])})"


def most_sensitive():
    sens = read("consumer_sensitivity")
    if sens is None:
        return "n/a"
    r = sens.sort_values("change").iloc[0]
    return f"{r['label'].lower()} ({fmt_pct(r['change'], 1)} per doubling of PM2.5)"


def fill_readme():
    tpl = C.ROOT / "README_template.md"
    if not tpl.exists():
        return
    total = read("level1_main_event_total").set_index("series")
    groups = read("level3_groups").set_index("key")
    diffs = read("level3_differences").set_index("comparison")
    quality = read("trip_quality").iloc[0]
    placebo = read("robustness_placebo")
    l1 = load_json("level1_summary", {})
    nb = load_json("level3_summary", {}).get("neighborhoods", {}).get("peak_day")
    pa = placebo[placebo["series"] == "all"]["change"] if placebo is not None and len(placebo) else pd.Series([np.nan])
    vals = {
        "N_TRIPS": f"{quality['clean_trips'] / 1e6:.1f} million",
        "PEAK_CHANGE": fmt_pct(l1.get("peak_day_change_all", np.nan)),
        "MAIN_CHANGE": fmt_pct(total.loc["all", "change"]),
        "MAIN_CI": ci(total.loc["all", "ci_low"], total.loc["all", "ci_high"]),
        "MISSING": fmt_int(total.loc["all", "rides_missing"]),
        "CASUAL": fmt_pct(groups.loc["casual", "change"]),
        "MEMBER": fmt_pct(groups.loc["member", "change"]),
        "GAP": f"{abs(diffs.loc['Casual minus members', 'difference']) * 100:.0f}",
        "COMMUTE": fmt_pct(groups.loc["commute", "change"]),
        "OTHER": fmt_pct(groups.loc["other", "change"]),
        "EBIKE": fmt_pct(groups.loc["electric_bike", "change"]),
        "CLASSIC": fmt_pct(groups.loc["classic_bike", "change"]),
        "PLACEBO_RANGE": f"{fmt_pct(pa.min())} to {fmt_pct(pa.max())}",
        "AFTER_CASUAL": after_week("casual"),
        "AFTER_MEMBER": after_week("member"),
        "MOST_SENSITIVE": most_sensitive(),
        "INCOME_LINE": (f"Neighborhoods at the 75th income percentile changed {fmt_pct(nb['change_at_p75'])} on June 7, "
                        f"vs. {fmt_pct(nb['change_at_p25'])} at the 25th." if nb else "Neighborhood analysis not run."),
    }
    text = tpl.read_text(encoding="utf-8")
    for k, v in vals.items():
        text = text.replace("{{" + k + "}}", v)
    out = C.OUT / "README_filled.md"
    out.write_text(text, encoding="utf-8")
    log(f"  wrote {out} (copy it over README.md when you are happy with it)")


def main():
    ensure_dirs()
    log("Report: summary, Tableau files, README")
    export_tableau()
    build_summary()
    fill_readme()


if __name__ == "__main__":
    main()
