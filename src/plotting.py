"""
One look for every figure: quiet grey structure, one accent, consistent colors per entity.

Members are always blue, casual riders always orange, everything else grey, so a reader
who learns the colors on one chart can read the next one without a legend hunt.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"        # titles, values
INK2 = "#666666"       # axis labels, notes, reference lines
GRID = "#e7e7e7"       # gridlines
AXIS = "#c2c2c2"       # baselines
BLUE = "#257de0"       # accent / members / all riders
ORANGE = "#f47230"     # casual riders
GREY = "#a6a6a6"       # context data
GREY_DARK = "#7a7a7a"

SERIES_COLOR = {"all": BLUE, "member": BLUE, "casual": ORANGE,
                "classic_bike": GREY_DARK, "electric_bike": GREY_DARK}

# EPA's own AQI colors, used only as faint background bands on the air-quality panel.
AQI_COLORS = {"Good": "#00e400", "Moderate": "#ffff00", "Unhealthy for Sensitive Groups": "#ff7e00",
              "Unhealthy": "#ff0000", "Very Unhealthy": "#8f3f97", "Hazardous": "#7e0023"}
AQI_BANDS = [(0, 50, "Good"), (50, 100, "Moderate"), (100, 150, "Unhealthy for Sensitive Groups"),
             (150, 200, "Unhealthy"), (200, 300, "Very Unhealthy"), (300, 500, "Hazardous")]


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 26,
        "axes.labelcolor": INK2,
        "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    })


def subtitle(ax, text):
    """A one-line subtitle under the title, in secondary ink."""
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9.5, va="bottom", ha="left")


def source_note(fig, text, y=-0.02):
    fig.text(0.01, y, text, color=INK2, fontsize=8, ha="left", va="top")


def zero_line(ax, axis="y"):
    if axis == "y":
        ax.axhline(0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    else:
        ax.axvline(0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)


def pct_axis(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}%".replace("-", "−") if v else "0%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def synthetic_stamp(fig):
    """Every figure made from test data says so on the image itself."""
    from . import config as C
    if C.SYNTHETIC:
        fig.text(0.01, -0.075, "SYNTHETIC TEST DATA — NOT REAL RESULTS", ha="left", va="top",
                 color="#dc3c3d", fontsize=8.5, fontweight="bold")


def save(fig, path):
    synthetic_stamp(fig)
    fig.savefig(path)
    plt.close(fig)
    return path
