"""
Step 4b: the consumer-behavior lens. The same data, read the way a marketer would.

  a. Segments: how sensitive each customer segment is to bad air (the "elasticity" of
     its demand), including leisure-style round trips vs. one-way trips.
  b. Lost or postponed? Did the trips skipped during the smoke come back in the week
     after (pent-up demand), or were they gone for good?
  c. Time shifting: on the worst day, did people ride earlier, before the air got worst?

Bike trips here are the "purchases": a missing trip is a sale that did not happen.
"""
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from . import config as C
from .models import Counterfactual, bootstrap, change_summary, per_doubling, rhs
from .plotting import BLUE, GREY, GREY_DARK, INK, INK2, ORANGE, pct_axis, save, setup, source_note, subtitle, zero_line
from .utils import ensure_dirs, log, save_json, save_table

SEG_COLOR = {"member": BLUE, "casual": ORANGE}


def fit_window_models(panel, hold_days):
    models = {}
    for s in C.CONSUMER_SERIES:
        d = panel[panel["series"] == s].sort_values("hour").reset_index(drop=True)
        models[s] = Counterfactual(d, ~d["date"].isin(hold_days), rhs())
    return models


def segment_table(models, draws, tidx, main_days):
    tdates = models["all"].df["date"].to_numpy()[tidx]
    pos = np.where(np.isin(tdates, main_days.to_numpy()))[0]
    rows = []
    for s, m in models.items():
        rows.append({"segment": s, "label": C.SERIES_LABELS[s],
                     **change_summary(m.y[tidx[pos]], m.mu[tidx[pos]], draws[s][:, pos])})
    seg = pd.DataFrame(rows)
    # Paired gap: leisure-style round trips minus one-way trips.
    a = {s: models[s].y[tidx[pos]].sum() / draws[s][:, pos].sum(axis=1) - 1 for s in ["round_trip", "one_way"]}
    point = (seg.set_index("segment").loc["round_trip", "change"] - seg.set_index("segment").loc["one_way", "change"])
    gap = {"difference": float(point), "ci_low": float(np.percentile(a["round_trip"] - a["one_way"], 2.5)),
           "ci_high": float(np.percentile(a["round_trip"] - a["one_way"], 97.5))}
    return seg, gap


def rebound(models, draws, tidx, main_days, window_days, after_days):
    """Were skipped trips made up later?

    Two views of the same question:
      - after-week change: trips in the clean-air days after the event vs. expected. Above
        zero = pent-up demand (people came back and rode extra).
      - recovered share: 1 - (trips still missing at the end of the window / trips lost on
        June 6-8). Intuitive, but noisy: it divides a week of day-to-day noise by three days
        of losses, so read its interval before its point estimate.
    """
    tdates = models["all"].df["date"].to_numpy()[tidx]
    ev = np.where(np.isin(tdates, main_days.to_numpy()))[0]
    win = np.where(np.isin(tdates, window_days.to_numpy()))[0]
    aft = np.where(np.isin(tdates, after_days.to_numpy()))[0]
    rows, daily = [], []
    for s in ["all", "member", "casual"]:
        m = models[s]
        y, mu, dr = m.y[tidx], m.mu[tidx], draws[s]
        lost = mu[ev].sum() - y[ev].sum()
        net = mu[win].sum() - y[win].sum()
        lost_b = dr[:, ev].sum(axis=1) - y[ev].sum()
        net_b = dr[:, win].sum(axis=1) - y[win].sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            share_b = 1 - net_b / lost_b
        share_b = share_b[np.isfinite(share_b)]
        after = change_summary(y[aft], mu[aft], dr[:, aft])
        rows.append({"segment": s, "label": C.SERIES_LABELS[s],
                     "after_week_change": after["change"], "after_ci_low": after["ci_low"],
                     "after_ci_high": after["ci_high"], "trips_lost_june_6_8": lost,
                     "net_trips_lost_by_end": net, "recovered_share": 1 - net / lost if lost else np.nan,
                     "ci_low": float(np.percentile(share_b, 2.5)), "ci_high": float(np.percentile(share_b, 97.5))})
        d = pd.DataFrame({"date": tdates, "actual": y, "expected": mu}).groupby("date").sum().reset_index()
        d["change"] = d["actual"] / d["expected"] - 1
        d["cumulative_missing"] = (d["expected"] - d["actual"]).cumsum()
        daily.append(d.assign(segment=s))
    return pd.DataFrame(rows), pd.concat(daily, ignore_index=True)


def time_shift(models):
    """On the peak day, change vs. expected in each part of the day."""
    rows = []
    peak = pd.Timestamp(C.PEAK_DAY)
    for s in ["member", "casual"]:
        m = models[s]
        df = m.df.assign(expected=m.mu)
        day = df[df["date"] == peak]
        for part, hours in C.DAY_PARTS.items():
            h = day[day["hod"].isin(list(hours))]
            rows.append({"segment": s, "day_part": part, "actual": h["rides"].sum(), "expected": h["expected"].sum(),
                         "change": h["rides"].sum() / h["expected"].sum() - 1,
                         "mean_aqi": h["aqi"].mean()})
    return pd.DataFrame(rows)


def sensitivity(panel):
    rows = []
    for s in ["member", "casual", "round_trip", "one_way", "electric_bike", "classic_bike"]:
        d = panel[panel["series"] == s].reset_index(drop=True)
        rows.append({"segment": s, "label": C.SERIES_LABELS[s], **per_doubling(d, rhs())})
    return pd.DataFrame(rows)


def rebound_figure(daily, reb):
    lo = pd.Timestamp(C.MAIN_EVENT_DAYS[0]) - pd.Timedelta(days=3)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for s in ["member", "casual"]:
        d = daily[(daily["segment"] == s) & (daily["date"] >= lo)]
        ax.plot(d["date"], d["change"], color=SEG_COLOR[s], lw=2, marker="o", ms=5, mec="white", mew=1.2)
        last = d.iloc[-1]
        ax.text(last["date"] + pd.Timedelta(hours=10), last["change"], C.SERIES_LABELS[s], color=INK,
                fontsize=9, va="center")
    for dd in C.MAIN_EVENT_DAYS:
        ax.axvspan(pd.Timestamp(dd) - pd.Timedelta(hours=12), pd.Timestamp(dd) + pd.Timedelta(hours=12),
                   color=INK, alpha=0.05, lw=0)
    zero_line(ax)
    pct_axis(ax)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Trips vs. expected")
    r = reb.set_index("segment")
    c = r.loc["casual"]
    pct = lambda v: f"{v * 100:+.0f}%".replace("-", "−")
    if c["after_ci_low"] > 0:
        title = f"Casual riders came back: {pct(c['after_week_change'])} vs. normal in the week after"
    elif c["after_ci_high"] < 0:
        title = f"Casual riders stayed away: {pct(c['after_week_change'])} vs. normal in the week after"
    else:
        title = f"Skipped casual trips were not clearly made up: {pct(c['after_week_change'])} the week after"
    ax.set_title(title)
    m = r.loc["member"]
    subtitle(ax, f"Daily trips vs. a model trained without these two weeks. Week after, 95% interval: casual "
                 f"{pct(c['after_ci_low'])} to {pct(c['after_ci_high'])}, members {pct(m['after_ci_low'])} to "
                 f"{pct(m['after_ci_high'])}.")
    source_note(fig, "Shaded: June 6–8. Above zero after the smoke would mean pent-up demand: people riding extra "
                     "to make up skipped trips.")
    return save(fig, C.FIG / "fig08_lost_or_postponed.png")


def sensitivity_figure(sens):
    order = sens.sort_values("change")
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for yi, (_, r) in zip(y, order.iterrows()):
        c = SEG_COLOR.get(r["segment"], GREY_DARK)
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=c, lw=2, alpha=0.85)
        ax.scatter([r["change"]], [yi], s=60, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(r["ci_low"] - 0.004, yi, f"{r['change'] * 100:+.1f}%".replace("-", "−"), ha="right", va="center",
                fontsize=9, color=INK)
    ax.set_yticks(y, order["label"])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    zero_line(ax, axis="x")
    pct_axis(ax, axis="x")
    ax.set_xlim(order["ci_low"].min() - 0.03, max(0.01, order["ci_high"].max() + 0.01))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in hourly trips each time PM2.5 doubles")
    most, least = order.iloc[0], order.iloc[-1]
    num = lambda v: f"{v * 100:+.1f}%".replace("-", "−")
    if (order["ci_high"] > 0).all():  # no segment clearly moves with a smooth dose of pollution
        ax.set_title("No segment reacts smoothly to pollution; the drop comes at a threshold")
    else:
        ax.set_title(f"{most['label']} are the most air-sensitive segment: {num(most['change'])} per doubling of PM2.5")
    subtitle(ax, f"Least sensitive: {least['label'].lower()} ({num(least['change'])}). "
                 "Same controls as Level 1; lines = 95% interval.")
    source_note(fig, "Read it like a price elasticity: how much demand moves when conditions get worse.")
    return save(fig, C.FIG / "fig09_segment_sensitivity.png")


def main():
    ensure_dirs()
    setup()
    log("Consumer-behavior lens: segments, lost vs. postponed trips, time shifting")
    panel = pd.read_parquet(C.PROCESSED / "panel_hourly.parquet")
    day_info = pd.read_parquet(C.PROCESSED / "day_info.parquet")
    affected = set(day_info.loc[day_info["smoke_affected"], "date"])
    main_days = pd.to_datetime(C.MAIN_EVENT_DAYS)
    window_days = pd.date_range(main_days[0], C.REBOUND_END, freq="D")
    after_days = pd.DatetimeIndex([d for d in window_days if d > main_days[-1] and d not in affected])
    # Hold out the event AND the week after, so any catch-up riding is not learned as "normal".
    models = fit_window_models(panel, affected | set(window_days))
    target = models["all"].df["date"].isin(window_days).to_numpy()
    draws, tidx = bootstrap(models, target, reps=C.CONSUMER_REPS)

    seg, gap = segment_table(models, draws, tidx, main_days)
    reb, daily = rebound(models, draws, tidx, main_days, window_days, after_days)
    shift = time_shift(models)
    sens = sensitivity(panel)
    save_table(seg, "consumer_segments")
    save_table(reb, "consumer_lost_or_postponed")
    save_table(daily.assign(date=daily["date"].dt.strftime("%Y-%m-%d")), "consumer_daily_window")
    save_table(shift, "consumer_time_of_day")
    save_table(sens, "consumer_sensitivity")
    save_json({"round_minus_one_way": gap}, "consumer_summary")
    daily.to_csv(C.TABLEAU / "consumer_daily_window.csv", index=False)
    rebound_figure(daily, reb)
    sensitivity_figure(sens)
    for _, r in reb.iterrows():
        log(f"  {r['label']:<14} lost {r['trips_lost_june_6_8']:,.0f} trips on June 6-8; week after "
            f"{r['after_week_change'] * 100:+.1f}% [{r['after_ci_low'] * 100:+.1f}, {r['after_ci_high'] * 100:+.1f}]")
    log(f"  round trips minus one-way: {gap['difference'] * 100:+.1f} pts "
        f"[{gap['ci_low'] * 100:+.1f}, {gap['ci_high'] * 100:+.1f}]")


if __name__ == "__main__":
    main()
