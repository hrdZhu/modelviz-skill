"""传染病 SEIR 模型曲线图

展示 SEIR 模型各人群变化、峰值及干预措施的削峰效果。

数据列（data/data.csv，示例为模拟数据）：parameter, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.integrate import solve_ivp

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "data.csv"
OUTPUT_FILE = HERE / "output" / "preview.png"

PALETTE = ["#23609E", "#E39A2D", "#138D7D", "#CF5440", "#7C62B8", "#5C9E31", "#C95F93", "#3AA0C9"]
INK, MUTED, HAIR = "#1E2A36", "#6B7785", "#E3E8ED"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
_wanted = ["Arial", "Liberation Sans", "Microsoft YaHei", "PingFang SC", "SimHei",
           "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams.update({
    "font.family": [name for name in _wanted if name in _fonts],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9AA5B1",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.unicode_minus": False, "grid.color": HAIR, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "pdf.fonttype": 42, "svg.fonttype": "none",
})


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    return pd.DataFrame({"parameter": ["R0", "incubation_days", "infectious_days", "initial_share", "start_day", "contact_cut"], "value": [2.8, 5, 7, 1e-4, 45, .4]})


def draw(data):
    p, t = data.set_index("parameter")["value"], np.linspace(0, 220, 881)

    def run(cut):
        def flow(day, s):
            beta = p["R0"] / p["infectious_days"] * (1 - cut * (day >= p["start_day"]))
            new, ill, well = beta * s[0] * s[2], s[1] / p["incubation_days"], s[2] / p["infectious_days"]
            return [-new, new - ill, ill - well, well]
        return solve_ivp(flow, (0, t[-1]), [1 - p["initial_share"], p["initial_share"], 0, 0], t_eval=t, max_step=1).y * 100

    free, held = run(0), run(p["contact_cut"])
    a, b = free[2].argmax(), held[2].argmax()
    fig, (left, right) = canvas(f"Cutting contacts by {p['contact_cut']:.0%} lowers the peak from {free[2, a]:.0f}% to {held[2, b]:.0f}%", f"SEIR model with R₀ = {p['R0']:g}; measures begin on day {p['start_day']:.0f}", (9.4, 4.6), ncols=2)
    for y, name, color in zip(held, ("Susceptible", "Exposed", "Infectious", "Recovered"), (PALETTE[0], PALETTE[1], PALETTE[3], PALETTE[2])):
        left.plot(t, y, color=color, lw=2.2, label=name)
    left.axvline(p["start_day"], color=MUTED, lw=1, ls="--")
    left.set(xlabel="Day", ylabel="Population, %", xlim=(0, t[-1]), ylim=(0, 100))
    left.legend(loc="center right")
    panel(left, "All groups, with measures")
    right.fill_between(t, free[2], color="#D5DCE2", lw=0, label="no measures")
    right.fill_between(t, held[2], color=PALETTE[3], alpha=.55, lw=0, label="with measures")
    for i, y in ((a, free[2]), (b, held[2])):
        right.annotate(f"day {t[i]:.0f}\n{y[i]:.1f}%", (t[i], y[i]), (0, 5), textcoords="offset points", ha="center", weight="bold")
    right.axvline(p["start_day"], color=MUTED, lw=1, ls="--")
    right.set(xlabel="Day", ylabel="Infectious, %", xlim=(0, t[-1]), ylim=(0, free[2, a] * 1.25))
    right.text(.98, .55, f"ever infected\n{100 - free[0, -1]:.0f}% → {100 - held[0, -1]:.0f}%", transform=right.transAxes, ha="right", va="center", color=MUTED)
    right.legend(loc="upper right")
    panel(right, "Infectious people")
    return fig


def main():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        demo_data().to_csv(DATA_FILE, index=False)
    figure = draw(pd.read_csv(DATA_FILE))
    figure.savefig(OUTPUT_FILE, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
