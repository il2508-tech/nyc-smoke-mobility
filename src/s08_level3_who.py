"""
Level 3: who changed?

  a. Casual riders vs members, e-bikes vs classic bikes (paired bootstrap differences)
  b. Commute hours vs other hours
  c. Trip length and round trips (did leisure rides get shorter?)
  d. Neighborhoods: did richer areas cut back more? (area-level, so read it with care)
  e. Subway vs Citi Bike: switching, or staying home?
  f. 311 complaints: did people notice?
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from . import config as C
from .models import change_summary
from .plotting import (BLUE, GREY, GREY_DARK, INK, INK2, ORANGE, pct_axis, save, setup, source_note, subtitle,
                       zero_line)
from .utils import comparison_days, ensure_dirs, log, save_json, save_table


# ---------------------------------------------------------------- helpers
def load_level1():
    preds = pd.read_parquet(C.PROCESSED / "counterfactual_hourly.parquet")
    z = np.load(C.PROCESSED / "bootstrap_draws.npz")
    tidx = z["target_idx"]
    per = {s: preds[preds["series"] == s].reset_index(drop=True) for s in C.SERIES}
    draws = {s: z[s] for s in C.SERIES}
    return per, draws, tidx


def sims(per, draws, tidx, s, pos):
    df = per[s]
    rows = tidx[pos]
    a = df["rides"].to_numpy()[rows].sum()
    e = df["expected"].to_numpy()[rows].sum()
    return a / e - 1, a / draws[s][:, pos].sum(axis=1) - 1


def paired(per, draws, tidx, s1, pos1, s2, pos2):
    p1, d1 = sims(per, draws, tidx, s1, pos1)
    p2, d2 = sims(per, draws, tidx, s2, pos2)
    diff = d1 - d2
    return {"difference": p1 - p2, "ci_low": float(np.percentile(diff, 2.5)),
            "ci_high": float(np.percentile(diff, 97.5))}


# ---------------------------------------------------------------- a + b
def groups_and_hours(per, draws, tidx):
    df0 = per["all"]
    tdates = df0["date"].to_numpy()[tidx]
    main = np.isin(tdates, pd.to_datetime(C.MAIN_EVENT_DAYS).to_numpy())
    commute = df0["commute_hour"].to_numpy()[tidx] == 1
    pos_main = np.where(main)[0]
    rows = []
    for s in ["casual", "member", "electric_bike", "classic_bike"]:
        df = per[s]
        r = change_summary(df["rides"].to_numpy()[tidx[pos_main]], df["expected"].to_numpy()[tidx[pos_main]],
                           draws[s][:, pos_main])
        rows.append({"group": C.SERIES_LABELS[s], "key": s, **r})
    for label, mask in [("Commute hours (all riders)", main & commute), ("Other hours (all riders)", main & ~commute)]:
        pos = np.where(mask)[0]
        df = per["all"]
        r = change_summary(df["rides"].to_numpy()[tidx[pos]], df["expected"].to_numpy()[tidx[pos]],
                           draws["all"][:, pos])
        rows.append({"group": label, "key": "commute" if "Commute" in label else "other", **r})
    for s in ["member", "casual"]:
        for label, mask in [("commute", main & commute), ("other", main & ~commute)]:
            pos = np.where(mask)[0]
            df = per[s]
            r = change_summary(df["rides"].to_numpy()[tidx[pos]], df["expected"].to_numpy()[tidx[pos]],
                               draws[s][:, pos])
            rows.append({"group": f"{C.SERIES_LABELS[s]}, {label} hours", "key": f"{s}_{label}", **r})
    groups = pd.DataFrame(rows)

    diffs = pd.DataFrame([
        {"comparison": "Casual minus members", **paired(per, draws, tidx, "casual", pos_main, "member", pos_main)},
        {"comparison": "E-bikes minus classic bikes",
         **paired(per, draws, tidx, "electric_bike", pos_main, "classic_bike", pos_main)},
        {"comparison": "Commute minus other hours (all riders)",
         **paired(per, draws, tidx, "all", np.where(main & commute)[0], "all", np.where(main & ~commute)[0])},
        {"comparison": "Members: commute minus other hours",
         **paired(per, draws, tidx, "member", np.where(main & commute)[0], "member", np.where(main & ~commute)[0])},
    ])
    return groups, diffs


def who_figure(groups, diffs):
    order = ["casual", "member", "electric_bike", "classic_bike", "commute", "other"]
    g = groups.set_index("key").loc[order].reset_index()
    colors = {"casual": ORANGE, "member": BLUE}
    y = np.arange(len(g))[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for yi, (_, r) in zip(y, g.iterrows()):
        c = colors.get(r["key"], GREY_DARK)
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=c, lw=2, solid_capstyle="round", alpha=0.85)
        ax.scatter([r["change"]], [yi], s=60, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(r["ci_low"] - 0.01, yi, f"{r['change'] * 100:+.0f}%".replace("-", "−"), color=INK, fontsize=9,
                va="center", ha="right")
    ax.set_yticks(y, g["group"])
    ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
    zero_line(ax, axis="x")
    pct_axis(ax, axis="x")
    lo = min(g["ci_low"].min() - 0.12, -0.1)
    ax.set_xlim(lo, max(0.05, g["ci_high"].max() + 0.05))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in trips vs. a normal day, June 6–8 combined")
    c = g.set_index("key")
    gap = diffs.set_index("comparison").loc["Casual minus members"]
    ax.set_title(f"Casual riders cut trips {abs(c.loc['casual', 'change']) * 100:.0f}%, "
                 f"members {abs(c.loc['member', 'change']) * 100:.0f}%")
    subtitle(ax, f"Gap: {abs(gap['difference']) * 100:.0f} points "
                 f"(95% interval {abs(gap['ci_high']) * 100:.0f}–{abs(gap['ci_low']) * 100:.0f}). "
                 "Lines = 95% interval for each group.")
    source_note(fig, "Commute hours = weekdays 7–10 am and 4–7 pm. Intervals come from the paired bootstrap "
                     "in Level 1.")
    return save(fig, C.FIG / "fig04_who_changed.png")


# ---------------------------------------------------------------- c
def trip_characteristics(day_info):
    path = C.PROCESSED / "daily_trip_stats.parquet"
    st = pd.read_parquet(path)
    st["day"] = pd.to_datetime(st["day"])
    rows = []
    for d in pd.to_datetime(C.MAIN_EVENT_DAYS):
        comps = comparison_days(d, day_info)
        for g in ["member", "casual"]:
            x = st[st["member_casual"] == g].set_index("day")
            if d not in x.index or not comps:
                continue
            base = x.loc[x.index.isin(comps)]
            rows.append({"date": d.strftime("%Y-%m-%d"), "rider_type": g,
                         "median_minutes": x.loc[d, "median_minutes"],
                         "median_minutes_normal": base["median_minutes"].mean(),
                         "round_trip_share": x.loc[d, "round_trip_share"],
                         "round_trip_share_normal": base["round_trip_share"].mean()})
    t = pd.DataFrame(rows)
    if len(t):
        t["minutes_change"] = t["median_minutes"] / t["median_minutes_normal"] - 1
        t["round_trip_points"] = t["round_trip_share"] - t["round_trip_share_normal"]
    return t


# ---------------------------------------------------------------- d
def neighborhoods(day_info, min_base=30):
    need = [C.PROCESSED / f for f in ["stations_geo.parquet", "station_daily.parquet", "area_income.parquet"]]
    if not all(p.exists() for p in need):
        log("  neighborhoods: missing geography or income, skipping")
        return None
    st = pd.read_parquet(need[0])
    sd = pd.read_parquet(need[1])
    inc = pd.read_parquet(need[2])
    sd["day"] = pd.to_datetime(sd["day"])
    sd = sd.merge(st[["station_id", "modzcta"]], on="station_id", how="inner").dropna(subset=["modzcta"])

    def area_change(days):
        ev, bs = [], []
        for d in days:
            comps = comparison_days(d, day_info)
            day_tot = sd[sd["day"] == d].groupby("modzcta")["rides"].sum()
            base_tot = sd[sd["day"].isin(comps)].groupby("modzcta")["rides"].sum() / max(len(comps), 1)
            ev.append(day_tot)
            bs.append(base_tot)
        ev = pd.concat(ev, axis=1).fillna(0).sum(axis=1)
        bs = pd.concat(bs, axis=1).fillna(0).sum(axis=1)
        out = pd.DataFrame({"event_rides": ev, "normal_rides": bs}).fillna(0)
        out["log_ratio"] = np.log((out["event_rides"] + 1) / (out["normal_rides"] + 1))
        out["change"] = np.exp(out["log_ratio"]) - 1
        return out

    peak = area_change([pd.Timestamp(C.PEAK_DAY)])
    three = area_change(pd.to_datetime(C.MAIN_EVENT_DAYS))
    comps_peak = comparison_days(C.PEAK_DAY, day_info)
    member_share = (sd[sd["day"].isin(comps_peak)].groupby(["modzcta", "member_casual"])["rides"].sum()
                    .unstack(fill_value=0))
    member_share = (member_share.get("member", 0) / member_share.sum(axis=1)).rename("member_share")

    results = {}
    tables = {}
    for name, t in [("peak_day", peak), ("june_6_8", three)]:
        a = t.join(inc.set_index("modzcta")[["median_income", "population", "borough", "label"]]).join(member_share)
        a = a[(a["normal_rides"] >= min_base * (1 if name == "peak_day" else 3)) & a["median_income"].notna()]
        a = a.reset_index().rename(columns={"index": "modzcta"})
        if len(a) < 8:
            log(f"  neighborhoods: only {len(a)} areas with enough rides, skipping the regression")
            return None
        X = sm.add_constant(np.log(a["median_income"]))
        fit = sm.WLS(a["log_ratio"], X, weights=a["normal_rides"]).fit(cov_type="HC1")
        X2 = sm.add_constant(pd.DataFrame({"log_income": np.log(a["median_income"]),
                                           "member_share": a["member_share"].fillna(a["member_share"].mean())}))
        fit2 = sm.WLS(a["log_ratio"], X2, weights=a["normal_rides"]).fit(cov_type="HC1")
        q25, q75 = np.percentile(a["median_income"], [25, 75])
        b0, b1 = fit.params.iloc[0], fit.params.iloc[1]
        results[name] = {
            "areas": int(len(a)),
            "slope_per_doubling_income": float(b1 * np.log(2)),
            "slope_ci": [float((b1 - 1.96 * fit.bse.iloc[1]) * np.log(2)), float((b1 + 1.96 * fit.bse.iloc[1]) * np.log(2))],
            "income_p25": float(q25), "income_p75": float(q75),
            "change_at_p25": float(np.exp(b0 + b1 * np.log(q25)) - 1),
            "change_at_p75": float(np.exp(b0 + b1 * np.log(q75)) - 1),
            "slope_with_member_share_control": float(fit2.params["log_income"] * np.log(2)),
            "slope_with_control_ci": [float((fit2.params["log_income"] - 1.96 * fit2.bse["log_income"]) * np.log(2)),
                                      float((fit2.params["log_income"] + 1.96 * fit2.bse["log_income"]) * np.log(2))],
        }
        tables[name] = a
    boro = (tables["peak_day"].groupby("borough")[["event_rides", "normal_rides"]].sum())
    boro["change"] = boro["event_rides"] / boro["normal_rides"] - 1
    boro = boro.reset_index()

    stations = sd[sd["day"].isin(comps_peak)].groupby("station_id")["rides"].sum() / max(len(comps_peak), 1)
    st_peak = sd[sd["day"] == pd.Timestamp(C.PEAK_DAY)].groupby("station_id")["rides"].sum()
    stx = st.set_index("station_id")[["station_name", "lat", "lng", "modzcta", "borough"]].join(
        pd.DataFrame({"normal_rides": stations, "peak_day_rides": st_peak}).fillna(0), how="inner")
    stx = stx[stx["normal_rides"] >= 5]
    stx["change"] = (stx["peak_day_rides"] + 1) / (stx["normal_rides"] + 1) - 1
    return {"results": results, "areas_peak": tables["peak_day"], "areas_3day": tables["june_6_8"],
            "boroughs": boro, "stations": stx.reset_index()}


def neighborhood_figure(nb):
    a = nb["areas_peak"]
    r = nb["results"]["peak_day"]
    fig, ax = plt.subplots(figsize=(9, 5))
    size = 18 + 260 * a["normal_rides"] / a["normal_rides"].max()
    ax.scatter(a["median_income"], a["change"], s=size, color=GREY, alpha=0.55, edgecolor="white", linewidth=1)
    xs = np.linspace(a["median_income"].min(), a["median_income"].max(), 100)
    X = sm.add_constant(np.log(a["median_income"]))
    fit = sm.WLS(a["log_ratio"], X, weights=a["normal_rides"]).fit()
    ax.plot(xs, np.exp(fit.params.iloc[0] + fit.params.iloc[1] * np.log(xs)) - 1, color=BLUE, lw=2)
    ax.set_xscale("log")
    ticks = [t for t in [30000, 50000, 75000, 100000, 150000, 200000, 250000]
             if a["median_income"].min() * 0.9 <= t <= a["median_income"].max() * 1.1]
    ax.set_xticks(ticks, [f"\\${t / 1000:.0f}k" for t in ticks])
    ax.minorticks_off()
    pct_axis(ax)
    zero_line(ax)
    ax.set_xlabel("Median household income of the neighborhood (log scale)")
    ax.set_ylabel(f"Trips on {pd.Timestamp(C.PEAK_DAY):%b} {pd.Timestamp(C.PEAK_DAY).day} vs. normal")
    p25, p75 = r["change_at_p25"], r["change_at_p75"]
    lo, hi = r["slope_ci"]
    if lo <= 0 <= hi:  # the income slope is not clearly different from zero
        title = (f"Richer and poorer neighborhoods cut back about the same: {abs(p75) * 100:.0f}% vs. "
                 f"{abs(p25) * 100:.0f}%")
    elif abs(p75) > abs(p25):
        title = (f"Richer neighborhoods cut back more: {abs(p75) * 100:.0f}% vs. {abs(p25) * 100:.0f}% "
                 "in poorer ones")
    else:
        title = (f"Poorer neighborhoods cut back more: {abs(p25) * 100:.0f}% vs. {abs(p75) * 100:.0f}% "
                 "in richer ones")
    ax.set_title(title)
    subtitle(ax, f"Each dot is a ZIP-code area ({r['areas']} with enough trips); bigger dot = more trips on a "
                 "normal day. Line = weighted fit.")
    source_note(fig, f"Richer and poorer = the 75th and 25th percentile of area income (\\${r['income_p75'] / 1000:.0f}k "
                     f"and \\${r['income_p25'] / 1000:.0f}k). An area-level pattern: it describes neighborhoods, not "
                     "individual riders. Income: Census ACS 2018–2022.")
    return save(fig, C.FIG / "fig05_neighborhood_income.png")


# ---------------------------------------------------------------- e + f
def subway_and_311(day_info):
    out = {}
    daily = pd.read_parquet(C.PROCESSED / "daily_rides.parquet")
    sub_path = C.PROCESSED / "subway_daily.parquet"
    c311_path = C.PROCESSED / "complaints_daily.parquet"
    rows = []
    sub = pd.read_parquet(sub_path).set_index("date")["subway_ridership"] if sub_path.exists() else None
    bike = daily.set_index("date")["all"]
    for d in pd.to_datetime(C.MAIN_EVENT_DAYS):
        comps = comparison_days(d, day_info)
        row = {"date": d.strftime("%Y-%m-%d"), "comparison_days": ", ".join(c.strftime("%b %d") for c in comps),
               "citibike_change": bike.loc[d] / bike.loc[bike.index.isin(comps)].mean() - 1}
        if sub is not None and d in sub.index:
            row["subway_change"] = sub.loc[d] / sub.loc[sub.index.isin(comps)].mean() - 1
        rows.append(row)
    out["modes"] = pd.DataFrame(rows)
    if c311_path.exists():
        c = pd.read_parquet(c311_path)
        out["complaints"] = c
    return out


def context_figure(ctx):
    has_sub = "subway_change" in ctx["modes"].columns
    has_311 = "complaints" in ctx
    if not (has_sub or has_311):
        return None
    ncols = int(has_sub) + int(has_311)
    fig, axes = plt.subplots(1, ncols, figsize=(11 if ncols == 2 else 7, 4.3),
                             gridspec_kw={"width_ratios": [1.6, 1] if ncols == 2 else [1], "wspace": 0.28})
    axes = np.atleast_1d(axes)
    i = 0
    if has_311:
        ax = axes[i]
        c = ctx["complaints"]
        main = c["date"].isin(pd.to_datetime(C.MAIN_EVENT_DAYS))
        ax.bar(c["date"], c["air_quality_complaints"], width=0.8, color=np.where(main, BLUE, GREY))
        peak = c.loc[c["air_quality_complaints"].idxmax()]
        normal = c.loc[~main, "air_quality_complaints"].median()
        ax.annotate(f"{peak['date']:%b} {peak['date'].day}: {int(peak['air_quality_complaints']):,}",
                    xy=(peak["date"], peak["air_quality_complaints"]), xytext=(8, -2),
                    textcoords="offset points", fontsize=9, color=INK, va="top")
        smoke_peak = c.loc[main, "air_quality_complaints"].max()
        if smoke_peak < 1.5 * normal:
            ttl = "311 air complaints barely rose during the smoke"
        else:
            ttl = f"311 air complaints hit {smoke_peak / max(normal, 1):.0f}× normal in the smoke"
        ax.set_title(ttl, fontsize=11.5)
        subtitle(ax, f"Complaints per day, May–July 2023. Normal day: {normal:.0f}; worst smoke day: "
                     f"{int(c.loc[main, 'air_quality_complaints'].max())}")
        ax.grid(axis="x", visible=False)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        i += 1
    if has_sub:
        ax = axes[i]
        m = ctx["modes"]
        x = np.arange(len(m))
        ax.bar(x - 0.17, m["citibike_change"], width=0.3, color=BLUE, label="Citi Bike")
        ax.bar(x + 0.17, m["subway_change"], width=0.3, color=GREY_DARK, label="Subway")
        for xi, v in zip(x - 0.17, m["citibike_change"]):
            ax.text(xi, v - 0.01, f"{v * 100:.0f}%".replace("-", "−"), ha="center", va="top", fontsize=8.5, color=INK)
        for xi, v in zip(x + 0.17, m["subway_change"]):
            ax.text(xi, v - 0.01 if v < 0 else v + 0.01, f"{v * 100:.0f}%".replace("-", "−"), ha="center",
                    va="top" if v < 0 else "bottom", fontsize=8.5, color=INK)
        ax.set_xticks(x, [pd.Timestamp(d).strftime("%a %b %d") for d in m["date"]])
        zero_line(ax)
        pct_axis(ax)
        ax.set_ylim(min(m[["citibike_change", "subway_change"]].min().min() * 1.3, -0.1), 0.06)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower left")
        worst = m.loc[m["citibike_change"].idxmin()]
        ax.set_title(f"Bikes fell {abs(worst['citibike_change']) * 100:.0f}%, the subway "
                     f"{abs(worst['subway_change']) * 100:.0f}%", fontsize=11.5)
        subtitle(ax, "Change vs. the same weekday 1–2 weeks before and after")
    source_note(fig, "Sources: NYC 311 Service Requests (complaint type 'Air Quality'); MTA Subway Hourly "
                     "Ridership; Citi Bike trip data.")
    return save(fig, C.FIG / "fig06_context_311_subway.png")


def main():
    ensure_dirs()
    setup()
    log("Level 3: who changed")
    day_info = pd.read_parquet(C.PROCESSED / "day_info.parquet")
    per, draws, tidx = load_level1()

    groups, diffs = groups_and_hours(per, draws, tidx)
    save_table(groups, "level3_groups")
    save_table(diffs, "level3_differences")
    who_figure(groups, diffs)
    for _, r in diffs.iterrows():
        log(f"  {r['comparison']:<40} {r['difference'] * 100:+.1f} pts [{r['ci_low'] * 100:+.1f}, {r['ci_high'] * 100:+.1f}]")

    trips = trip_characteristics(day_info)
    save_table(trips, "level3_trip_characteristics")

    summary = {}
    nb = neighborhoods(day_info)
    if nb is not None:
        save_table(nb["areas_peak"], "level3_neighborhoods_peak_day")
        save_table(nb["boroughs"], "level3_boroughs_peak_day")
        nb["stations"].to_csv(C.TABLEAU / "stations_peak_day_change.csv", index=False)
        neighborhood_figure(nb)
        summary["neighborhoods"] = nb["results"]
        r = nb["results"]["peak_day"]
        log(f"  neighborhoods: change at 25th pct income {r['change_at_p25'] * 100:+.0f}%, "
            f"at 75th {r['change_at_p75'] * 100:+.0f}% ({r['areas']} areas)")

    ctx = subway_and_311(day_info)
    save_table(ctx["modes"], "level3_bike_vs_subway")
    if "complaints" in ctx:
        c = ctx["complaints"]
        main_mask = c["date"].isin(pd.to_datetime(C.MAIN_EVENT_DAYS))
        summary["complaints"] = {"peak_day": c.loc[c["air_quality_complaints"].idxmax(), "date"].strftime("%Y-%m-%d"),
                                 "peak": int(c["air_quality_complaints"].max()),
                                 "normal_median": float(c.loc[~main_mask, "air_quality_complaints"].median())}
    context_figure(ctx)
    save_json(summary, "level3_summary")


if __name__ == "__main__":
    main()
