"""
Step 5: try to break the result.

1. Placebo weeks: pretend the smoke hit on an ordinary Tuesday-Thursday, run the exact same
   method, and see what "drop" it reports. A good method reports roughly zero for fake
   events. If it found big drops on normal weeks, the real drop would mean nothing.
2. Specification checks: change one modeling choice at a time and see if the headline moves.
"""
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from .models import Counterfactual, rhs
from .plotting import BLUE, GREY, INK, INK2, ORANGE, pct_axis, save, setup, source_note, subtitle, zero_line
from .utils import ensure_dirs, log, save_table


def placebo_sets(day_info, min_gap_days=5):
    days = day_info.set_index("date")
    affected = days.index[days["smoke_affected"]]
    sets = []
    for d in days.index:
        if d.dayofweek != 1:          # start on a Tuesday, like the real event
            continue
        trip = [d + pd.Timedelta(days=k) for k in range(3)]
        if any(x not in days.index for x in trip):
            continue
        if any(bool(days.loc[x, "smoke_affected"]) or bool(days.loc[x, "holiday"]) for x in trip):
            continue
        if len(affected) and min(abs((x - a).days) for x in trip for a in affected) < min_gap_days:
            continue
        sets.append(trip)
    return sets


def change_over(model, mask):
    return model.y[mask].sum() / model.mu[mask].sum() - 1


def run_placebos(panel, day_info):
    affected = set(day_info.loc[day_info["smoke_affected"], "date"])
    rows = []
    for trip in placebo_sets(day_info):
        for s in ["all", "member", "casual"]:
            d = panel[panel["series"] == s].sort_values("hour").reset_index(drop=True)
            fake = d["date"].isin(trip).to_numpy()
            train = ~d["date"].isin(affected).to_numpy() & ~fake
            m = Counterfactual(d, train, rhs())
            rows.append({"placebo_start": trip[0].strftime("%Y-%m-%d"), "series": s,
                         "change": change_over(m, fake)})
    return pd.DataFrame(rows)


def stricter_cleaning_series(max_minutes=60):
    if not C.DB_PATH.exists():
        return None
    con = duckdb.connect(str(C.DB_PATH), read_only=True)
    h = con.execute(f"""SELECT start_hour AS hour, count(*) AS rides FROM trips_clean
                        WHERE duration_min <= {max_minutes} GROUP BY 1""").df()
    con.close()
    h["hour"] = pd.to_datetime(h["hour"])
    return h


def run_specs(panel, day_info):
    affected = set(day_info.loc[day_info["smoke_affected"], "date"])
    main_days = pd.to_datetime(C.MAIN_EVENT_DAYS)
    d = panel[panel["series"] == "all"].sort_values("hour").reset_index(drop=True)
    base_train = ~d["date"].isin(affected).to_numpy()
    event = d["date"].isin(main_days).to_numpy()
    lo = main_days[0] - pd.Timedelta(weeks=4)
    hi = main_days[-1] + pd.Timedelta(weeks=4)
    near = d["date"].between(lo, hi).to_numpy()

    specs = [
        ("Main model", rhs(), base_train, event, d),
        ("No weather controls", rhs(weather=False), base_train, event, d),
        ("Stiffer seasonal trend (3 df)", rhs(spline_df=3), base_train, event, d),
        ("Bendier seasonal trend (8 df)", rhs(spline_df=8), base_train, event, d),
        ("Add a school-day control", rhs(school=True), base_train, event, d),
        ("Train only on the 4 weeks either side", rhs(spline_df=3), base_train & near, event, d),
        ("June 6-7 only (drop the no-school June 8)", rhs(), base_train,
         d["date"].isin(main_days[:2]).to_numpy(), d),
    ]
    strict = stricter_cleaning_series()
    if strict is not None:
        d2 = d.drop(columns="rides").merge(strict, on="hour", how="left").fillna({"rides": 0})
        specs.append(("Stricter cleaning (trips up to 60 min)", rhs(), base_train, event, d2))

    rows = []
    for label, f, train, target, data in specs:
        m = Counterfactual(data, train, f)
        rows.append({"specification": label, "change": change_over(m, target)})
    out = pd.DataFrame(rows)
    out["difference_from_main"] = out["change"] - out["change"].iloc[0]
    return out


def placebo_figure(placebo, real):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    rng = np.random.default_rng(0)
    series = [("all", "All riders"), ("member", "Members"), ("casual", "Casual riders")]
    for i, (s, label) in enumerate(series):
        yrow = len(series) - 1 - i
        p = placebo[placebo["series"] == s]["change"].to_numpy()
        y = np.full(len(p), yrow) + rng.uniform(-0.12, 0.12, len(p))
        ax.scatter(p, y, s=36, color=GREY, edgecolor="white", linewidth=1, zorder=2)
        rv = real.loc[real["series"] == s, "change"].iloc[0]
        c = {"all": BLUE, "member": BLUE, "casual": ORANGE}[s]
        ax.scatter([rv], [yrow], s=80, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        tag = "June 6–8: " if i == 0 else ""
        ax.text(rv, yrow + 0.24, f"{tag}{rv * 100:+.0f}%".replace("-", "−"), ha="center", fontsize=9, color=INK)
        if i == 0 and len(p):
            ax.text(np.median(p), yrow + 0.24, "fake weeks", ha="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(series)), [lab for _, lab in series][::-1])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    zero_line(ax, axis="x")
    pct_axis(ax, axis="x")
    ax.set_ylim(-0.6, len(series) - 0.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change the method reports vs. a normal day")
    pa = placebo[placebo["series"] == "all"]["change"]
    ax.set_title("Fake smoke weeks land near zero; the real one does not")
    subtitle(ax, (f"On {placebo['placebo_start'].nunique()} ordinary Tue–Thu stretches with clean air, the same "
                  f"method reports {pa.min() * 100:+.0f}% to {pa.max() * 100:+.0f}% for all riders").replace("-", "−"))
    source_note(fig, "Grey dots: one placebo week each, where the right answer is about 0%. Colored dots: the "
                     "real smoke days.")
    return save(fig, C.FIG / "fig07_placebo_check.png")


def main():
    ensure_dirs()
    setup()
    log("Robustness: placebo weeks and specification checks")
    panel = pd.read_parquet(C.PROCESSED / "panel_hourly.parquet")
    day_info = pd.read_parquet(C.PROCESSED / "day_info.parquet")
    placebo = run_placebos(panel, day_info)
    save_table(placebo, "robustness_placebo")
    specs = run_specs(panel, day_info)
    save_table(specs, "robustness_specifications")
    for _, r in specs.iterrows():
        log(f"  {r['specification']:<45} {r['change'] * 100:+.1f}%")
    real = pd.read_csv(C.TAB / "level1_main_event_total.csv")
    if len(placebo):
        placebo_figure(placebo, real)
        pa = placebo[placebo["series"] == "all"]["change"]
        log(f"  placebo weeks ({placebo['placebo_start'].nunique()}): all riders {pa.min() * 100:+.1f}% to {pa.max() * 100:+.1f}%")


if __name__ == "__main__":
    main()
