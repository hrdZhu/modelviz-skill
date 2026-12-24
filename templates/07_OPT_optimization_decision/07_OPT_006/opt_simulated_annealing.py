"""模拟退火轨迹图

展示温度下降过程中目标值、接受劣解与最优值的变化。

数据列（data/data.csv，示例为模拟数据）：step, temperature, energy, move
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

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


def demo_data():
    rng = np.random.default_rng(6)
    x, heat, rows = 8.0, 12.0, []
    energy = lambda v: .5 * v ** 2 + 6 * np.sin(2.6 * v) + 8
    for step in range(1200):
        trial = x + rng.normal(0, .9)
        gain = energy(trial) - energy(x)
        if gain <= 0:
            state, x = "better", trial
        elif rng.random() < np.exp(-gain / heat):
            state, x = "worse accepted", trial
        else:
            state = "rejected"
        rows.append([step, heat, energy(x), state])
        heat *= .995
    return pd.DataFrame(rows, columns=["step", "temperature", "energy", "move"]).round(4)


def draw(data):
    best = data["energy"].cummin()
    worse = data[data["move"] == "worse accepted"]
    fig, (top, low) = canvas(f"The search settles at {best.iloc[-1]:.2f} after {int(best.idxmin())} steps", "Accepted energy and best-so-far; rolling acceptance rate falls with temperature", (7.4, 5.2), nrows=2, sharex=True, height_ratios=[2, 1])
    top.plot(data["step"], data["energy"], color="#A9BED0", lw=.8)
    top.scatter(worse["step"], worse["energy"], s=9, color=PALETTE[1], lw=0, alpha=.8, label="Worse move accepted")
    top.plot(data["step"], best, color=PALETTE[0], lw=2.4, label="Best so far")
    top.set_ylabel("Energy")
    top.legend(loc="upper right")
    low.fill_between(data["step"], (data["move"] != "rejected").rolling(60, min_periods=10).mean(), color=PALETTE[2], alpha=.35, lw=0, label="Acceptance rate")
    low.plot(data["step"], data["temperature"] / data["temperature"].max(), color=PALETTE[3], label="Temperature / T₀")
    low.set(xlabel="Step", ylabel="Rate", ylim=(0, 1.02), xlim=(0, len(data)))
    low.legend(loc="upper right")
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
