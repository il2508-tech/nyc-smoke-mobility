"""
Level 1: how big was the drop?

Two methods that should agree:
  1. Simple: compare each smoke day with the same weekday 1 and 2 weeks before and after.
  2. Model: predict each hour from normal days (time, season, weather), then compare.
The model is the main result; the simple method is the sanity check you can explain in
one sentence.
"""
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from . import config as C
from .models import Counterfactual, bootstrap, change_summary, rhs
from .plotting import (AQI_BANDS, AQI_COLORS, BLUE, GREY, INK, INK2, pct_axis, save, setup, source_note,
                       subtitle, zero_line)
from .utils import comparison_days, ensure_dirs, log, save_json, save_table


def fit_all(panel, affected_days, formula):
    models = {}
    for s in C.SERIES:
        d = panel[panel["series"] == s].sort_values("hour").reset_index(drop=True)
        train = ~d["date"].isin(affected_days)
        models[s] = Counterfactual(d, train, formula)
    return models


def simple_comparison(daily, day_info, days, series=("all", "member", "casual")):
    rows = []
    for d in days:
        comps = comparison_days(d, day_info)
        for s in series:
            actual = float(daily.loc[daily["date"] == d, s].iloc[0])
            base = float(daily.loc[daily["date"].isin(comps), s].mean()) if comps else np.nan
            rows.append({"series": s, "date": d, "actual": actual, "comparison_mean": base,
                         "change": actual / base - 1 if base else np.nan,
                         "comparison_days": ", ".join(c.strftime("%b %d") for c in comps)})
    return pd.DataFrame(rows)


def hero_figure(models, draws, tidx, air, headline):
    m = models["all"]
    df = m.df.assign(expected=m.mu)
    lo_t = pd.Timestamp(C.MAIN_EVENT_DAYS[0]) - pd.Timedelta(days=3)
    hi_t = pd.Timestamp(C.MAIN_EVENT_DAYS[-1]) + pd.Timedelta(days=3, hours=23)
    w = df[(df["hour"] >= lo_t) & (df["hour"] <= hi_t)]
    a = air[(air["hour"] >= lo_t) & (air["hour"] <= hi_t)]
    band = pd.DataFrame({"hour": m.df["hour"].to_numpy()[tidx],
                         "lo": np.percentile(draws["all"], 2.5, axis=0),
                         "hi": np.percentile(draws["all"], 97.5, axis=0)})
    band = band[(band["hour"] >= lo_t) & (band["hour"] <= hi_t)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.6], "hspace": 0.12})
    top_aqi = max(200, float(np.nanmax(a["aqi"])) * 1.08 if len(a) else 200)
    for lo, hi, cat in AQI_BANDS:
        if lo >= top_aqi:
            break
        ax1.axhspan(lo, min(hi, top_aqi), color=AQI_COLORS[cat], alpha=0.10, lw=0)
        ax1.text(1.005, (lo + min(hi, top_aqi)) / 2, cat.replace("Unhealthy for Sensitive Groups", "Sensitive"),
                 transform=ax1.get_yaxis_transform(), color=INK2, fontsize=7.5, va="center", ha="left")
    ax1.plot(a["hour"], a["aqi"], color=INK, lw=1.6)
    ax1.set_ylim(0, top_aqi)
    ax1.set_ylabel("Air quality index\n(NowCast)")
    ax1.grid(axis="x", visible=False)
    ax1.set_title(headline, loc="left")
    subtitle(ax1, "Hourly Citi Bike trips (all riders) vs. what a normal-air day with the same hour, "
                  "weekday and weather predicts")

    ax2.fill_between(band["hour"], band["lo"], band["hi"], color=GREY, alpha=0.25, lw=0,
                     label="Normal range (95%)")
    ax2.plot(w["hour"], w["expected"], color=GREY, lw=1.6, label="Expected on a normal day")
    ax2.plot(w["hour"], w["rides"], color=BLUE, lw=1.8, label="Actual trips")
    ax2.set_ylabel("Trips per hour")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.0))
    ax2.set_ylim(0, w[["rides", "expected"]].to_numpy().max() * 1.22)
    # Tick marks at midnight (day boundaries), day labels centered at noon.
    ax2.xaxis.set_major_locator(mdates.DayLocator())
    ax2.xaxis.set_major_formatter(plt.NullFormatter())
    ax2.xaxis.set_minor_locator(mdates.HourLocator(byhour=12))
    ax2.xaxis.set_minor_formatter(mdates.DateFormatter("%a\n%b %d"))
    ax2.tick_params(axis="x", which="minor", length=0, labelsize=9, labelcolor=INK2)
    ax2.grid(axis="x", visible=False)
    for d in C.MAIN_EVENT_DAYS:
        for ax in (ax1, ax2):
            ax.axvspan(pd.Timestamp(d), pd.Timestamp(d) + pd.Timedelta(hours=24), color=INK, alpha=0.035, lw=0)
    source_note(fig, "Sources: Citi Bike trip data; EPA AQS hourly PM2.5 (citywide median of NYC monitors); "
                     "Open-Meteo weather. Shaded days: June 6–8, 2023.")
    return save(fig, C.FIG / "fig01_hourly_story.png")


def daily_gap_figure(models, day_info, normal_sd):
    m = models["all"]
    d = (m.df.assign(expected=m.mu).groupby("date")[["rides", "expected"]].sum().reset_index()
         .merge(day_info[["date", "smoke_affected", "main_event"]], on="date"))
    d["gap"] = d["rides"] / d["expected"] - 1
    fig, ax = plt.subplots(figsize=(10, 4.4))
    lim = 2 * normal_sd
    ax.axhspan(np.exp(-lim) - 1, np.exp(lim) - 1, color=GREY, alpha=0.18, lw=0)
    ax.text(d["date"].iloc[0], np.exp(lim) - 1, "  normal-day range (±2 SD)", color=INK2, fontsize=8,
            va="bottom", ha="left")
    colors = [BLUE if s else GREY for s in d["smoke_affected"]]
    ax.bar(d["date"], d["gap"], width=0.75, color=colors)
    zero_line(ax)
    pct_axis(ax)
    worst = d.loc[d["gap"].idxmin()]
    ax.annotate(f"{worst['date']:%b %d}: {worst['gap'] * 100:+.0f}%".replace("-", "−"),
                xy=(worst["date"], worst["gap"]), xytext=(12, -4), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Trips vs. expected")
    normal_days = d[~d["smoke_affected"]]
    wn = normal_days.loc[normal_days["gap"].abs().idxmax()]
    smoke_days = d[d["smoke_affected"].astype(bool)]
    ws = smoke_days.loc[smoke_days["gap"].idxmin()] if len(smoke_days) else worst
    if not bool(worst["smoke_affected"]):  # also label the worst smoke day, since it is not the overall worst
        ax.annotate(f"{ws['date']:%b %d}: {ws['gap'] * 100:+.0f}%".replace("-", "−"),
                    xy=(ws["date"], ws["gap"]), xytext=(8, -4), textcoords="offset points",
                    color=INK, fontsize=9, va="center")
    day = lambda r: f"{r['date']:%B} {r['date'].day}"
    if abs(ws["gap"]) > 1.5 * abs(wn["gap"]):
        title = f"No normal day comes close: {day(ws)} fell {abs(ws['gap']) * 100:.0f}% short"
    elif abs(wn["gap"]) > abs(ws["gap"]):
        title = (f"{day(ws)} fell {abs(ws['gap']) * 100:.0f}% short, but one ordinary day, "
                 f"{day(wn)}, missed by more")
    else:
        title = (f"{day(ws)} fell {abs(ws['gap']) * 100:.0f}% short; the worst ordinary day "
                 f"missed by {abs(wn['gap']) * 100:.0f}%")
    ax.set_title(title)
    subtitle(ax, "Daily Citi Bike trips vs. the model's expectation, May–July 2023. Blue = smoke-affected days "
                 "(found from the air data).")
    source_note(fig, "Normal days are in-sample (the model was fit on them); smoke days are predicted, "
                     "never seen by the model.")
    return save(fig, C.FIG / "fig02_daily_gap.png")


def main():
    ensure_dirs()
    setup()
    log("Level 1: counterfactual models for every series")
    panel = pd.read_parquet(C.PROCESSED / "panel_hourly.parquet")
    day_info = pd.read_parquet(C.PROCESSED / "day_info.parquet")
    daily = pd.read_parquet(C.PROCESSED / "daily_rides.parquet")
    air = pd.read_parquet(C.PROCESSED / "air_hourly.parquet")
    affected = sorted(day_info.loc[day_info["smoke_affected"], "date"])
    main_days = pd.to_datetime(C.MAIN_EVENT_DAYS)

    models = fit_all(panel, affected, rhs())
    m_all = models["all"]
    target = m_all.df["date"].isin(affected).to_numpy()
    log(f"  bootstrap: {C.BOOTSTRAP_REPS} repetitions x {len(models)} series")
    draws, tidx = bootstrap(models, target)
    np.savez_compressed(C.PROCESSED / "bootstrap_draws.npz", target_idx=tidx, **draws)
    preds = pd.concat([m.df[["hour", "date", "series", "rides", "commute_hour", "aqi_cat"]].assign(expected=m.mu)
                       for m in models.values()], ignore_index=True)
    preds.to_parquet(C.PROCESSED / "counterfactual_hourly.parquet", index=False)

    tdates = m_all.df["date"].to_numpy()[tidx]
    rows, totals = [], []
    for s, m in models.items():
        for d in affected:
            pos = np.where(tdates == np.datetime64(d))[0]
            r = change_summary(m.y[tidx[pos]], m.mu[tidx[pos]], draws[s][:, pos])
            info = day_info.loc[day_info["date"] == d].iloc[0]
            rows.append({"series": s, "date": d.strftime("%Y-%m-%d"), "weekday": d.strftime("%a"),
                         "max_aqi": info["max_aqi"], "main_event": bool(info["main_event"]), **r})
        pos = np.where(np.isin(tdates, main_days.to_numpy()))[0]
        totals.append({"series": s, **change_summary(m.y[tidx[pos]], m.mu[tidx[pos]], draws[s][:, pos])})
    by_day = pd.DataFrame(rows)
    total = pd.DataFrame(totals)
    save_table(by_day, "level1_by_day")
    save_table(total, "level1_main_event_total")

    simple = simple_comparison(daily, day_info, main_days)
    save_table(simple.assign(date=simple["date"].dt.strftime("%Y-%m-%d")), "level1_simple_comparison")

    fit = []
    for s, m in models.items():
        r = m.day_log_resid
        fit.append({"series": s, "normal_days": len(r), "typical_daily_error": float(np.exp(r.abs().median()) - 1),
                    "daily_error_sd_log": float(r.std())})
    fit = pd.DataFrame(fit)
    save_table(fit, "level1_model_fit")

    peak = by_day[(by_day["series"] == "all") & (by_day["date"] == C.PEAK_DAY)]
    peak_change = float(peak["change"].iloc[0]) if len(peak) else float(total.loc[total["series"] == "all", "change"].iloc[0])
    headline = (f"On {pd.Timestamp(C.PEAK_DAY):%B} {pd.Timestamp(C.PEAK_DAY).day}, Citi Bike trips fell "
                f"{abs(peak_change) * 100:.0f}% below normal as the air turned hazardous")
    hero_figure(models, draws, tidx, air, headline)
    daily_gap_figure(models, day_info, float(fit.loc[fit["series"] == "all", "daily_error_sd_log"].iloc[0]))

    t_all = total[total["series"] == "all"].iloc[0]
    save_json({"affected_days": [d.strftime("%Y-%m-%d") for d in affected],
               "main_event_change_all": t_all["change"], "main_event_ci": [t_all["ci_low"], t_all["ci_high"]],
               "main_event_rides_missing_all": t_all["rides_missing"], "peak_day_change_all": peak_change},
              "level1_summary")
    for _, r in total.iterrows():
        log(f"  {C.SERIES_LABELS[r['series']]:<14} June 6-8: {r['change'] * 100:+.1f}% "
            f"[{r['ci_low'] * 100:+.1f}%, {r['ci_high'] * 100:+.1f}%]")


if __name__ == "__main__":
    main()
