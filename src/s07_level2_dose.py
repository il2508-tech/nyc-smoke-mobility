"""
Level 2: dose-response. Did rides fall MORE as the air got worse?

If people were reacting to the air (and not just to a news story), the drop should grow
step by step with the AQI category they saw on their phones. One regression on every hour
of May-July: the AQI category of the hour plus the same time, season and weather controls
as the Level 1 model.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from .models import dose_response, per_doubling, rhs
from .plotting import BLUE, INK2, ORANGE, pct_axis, save, setup, source_note, subtitle, zero_line
from .utils import AQI_SHORT, ensure_dirs, log, save_json, save_table


def figure(tab):
    cats = [c for c in tab["category"].unique()]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for s, color, off in [("member", BLUE, -0.12), ("casual", ORANGE, 0.12)]:
        t = tab[tab["series"] == s].set_index("category").reindex(cats)
        thin = t["n_days"] < 5
        ax.errorbar(x + off, t["change"], yerr=[t["change"] - t["ci_low"], t["ci_high"] - t["change"]],
                    fmt="none", ecolor=color, elinewidth=1.6, capsize=0, alpha=0.9)
        ax.scatter((x + off)[~thin.to_numpy()], t["change"][~thin], s=46, color=color, zorder=3,
                   edgecolor="white", linewidth=1.5, label=C.SERIES_LABELS[s])
        if thin.any():
            ax.scatter((x + off)[thin.to_numpy()], t["change"][thin], s=46, facecolor="white", zorder=3,
                       edgecolor=color, linewidth=1.6)
    zero_line(ax)
    pct_axis(ax)
    labels = [f"{AQI_SHORT[c]}\n{int(tab[(tab['category'] == c) & (tab['series'] == 'casual')]['n_hours'].iloc[0])} h"
              for c in cats]
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Change in trips vs. a 'Good' air hour")
    ax.legend(loc="lower left")
    # headline: the worst air seen for at least 10 hours, so one odd hour cannot carry the title
    hours = {c: int(tab[(tab["category"] == c) & (tab["series"] == "casual")]["n_hours"].iloc[0]) for c in cats}
    worst = [c for c in cats if hours[c] >= 10][-1]
    cw = tab[(tab["series"] == "casual") & (tab["category"] == worst)]["change"].iloc[0]
    mw = tab[(tab["series"] == "member") & (tab["category"] == worst)]["change"].iloc[0]
    ax.set_title(f"In {AQI_SHORT[worst].lower()} air ({hours[worst]} hours), casual trips fell "
                 f"{abs(cw) * 100:.0f}% and member trips {abs(mw) * 100:.0f}%")
    subtitle(ax, "Estimated change in hourly trips by the AQI people saw, holding hour, weekday, season and "
                 "weather fixed. Lines = 95% interval.")
    source_note(fig, "Hollow dots: air seen on fewer than 5 days, so the estimate is rough and its interval likely too narrow. "
                     "Hours under each label = hours of that air in May–July 2023.")
    return save(fig, C.FIG / "fig03_dose_response.png")


def main():
    ensure_dirs()
    setup()
    log("Level 2: dose-response by AQI category")
    panel = pd.read_parquet(C.PROCESSED / "panel_hourly.parquet")
    controls = rhs()
    tabs, doubling = [], []
    for s in ["all", "member", "casual", "classic_bike", "electric_bike"]:
        d = panel[panel["series"] == s].reset_index(drop=True)
        t = dose_response(d, controls).assign(series=s)
        tabs.append(t)
        doubling.append({"series": s, **per_doubling(d, controls)})
        worst = t.iloc[-1]
        log(f"  {C.SERIES_LABELS[s]:<14} {worst['category']}: {worst['change'] * 100:+.1f}% "
            f"[{worst['ci_low'] * 100:+.1f}, {worst['ci_high'] * 100:+.1f}]")
    tab = pd.concat(tabs, ignore_index=True)
    save_table(tab, "level2_dose_response")
    save_table(pd.DataFrame(doubling), "level2_per_doubling")
    figure(tab)
    # Is the drop monotone (each category at least as bad as the one before)?
    mono = {}
    for s in ["member", "casual"]:
        ch = tab[tab["series"] == s]["change"].to_numpy()
        mono[s] = bool(np.all(np.diff(ch) <= 0.02))
    save_json({"monotone_within_2pp": mono}, "level2_summary")


if __name__ == "__main__":
    main()
