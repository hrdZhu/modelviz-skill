"""蒙特卡洛输出不确定性图

用蒙特卡洛模拟的输出分布、累积概率与参数贡献展示不确定性。

数据列（data/data.csv，示例为模拟数据）：parameter, low, mode, high
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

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
    return pd.DataFrame({"parameter": ["Demand", "Price", "Unit cost", "Fixed cost", "Yield loss"], "low": [700, 42, 22, 5500, .02], "mode": [1000, 50, 28, 7500, .05], "high": [1250, 55, 39, 11000, .15]})


def model(X):  # replace: rows are samples, columns follow the parameter table
    demand, price, cost, fixed, loss = X.T
    return (demand * (1 - loss) * price - demand * cost - fixed) / 1000


def draw(data):
    rng = np.random.default_rng(0)
    X = rng.triangular(data["low"], data["mode"], data["high"], (20000, len(data)))
    out = model(X)
    risk, (p5, p50, p95) = (out < 0).mean(), np.quantile(out, [.05, .5, .95])
    rho = np.array([stats.spearmanr(x, out)[0] for x in X.T])
    fig, (ax, side) = canvas(f"The project loses money in {risk:.0%} of simulations", f"20,000 draws from triangular inputs; median {p50:.1f}k, 90% interval {p5:.1f}k to {p95:.1f}k", (9, 4.6), ncols=2, width_ratios=[1.8, 1])
    count, edge = np.histogram(out, 60)
    ax.bar(edge[:-1], count / len(out) * 100, width=np.diff(edge) * .92, align="edge", color=np.where(edge[1:] <= 0, PALETTE[3], PALETTE[0]), alpha=.85)
    ax.axvline(p50, color=INK, lw=1.4)
    ax.text(p50, ax.get_ylim()[1], " median", va="top")
    top = ax.get_ylim()[1]
    ax.plot([p5, p95], [top * 1.04] * 2, color=INK, lw=1.4, marker="|", ms=9)
    ax.text((p5 + p95) / 2, top * 1.06, "90% interval", ha="center", va="bottom", size=8.5)
    ax.text(edge[0], top * .5, f"loss\n{risk:.1%}", color=PALETTE[3], weight="bold", size=11)
    ax.set(xlabel="Profit, thousand", ylabel="Simulations, %", ylim=(0, top * 1.14))
    order = np.abs(rho).argsort()
    side.barh(range(len(order)), rho[order], height=.58, color=np.where(rho[order] > 0, PALETTE[0], PALETTE[3]))
    for i, j in enumerate(order):
        side.text(-.02 if rho[j] > 0 else .02, i, data["parameter"][j], ha="right" if rho[j] > 0 else "left", va="center")
        side.text(rho[j] + (.02 if rho[j] > 0 else -.02), i, f"{rho[j]:.2f}", ha="left" if rho[j] > 0 else "right", va="center", size=8.5)
    side.axvline(0, color=INK, lw=.9)
    side.set(yticks=[], xlim=(-1, 1), xlabel="Rank correlation with profit")
    side.spines["left"].set_visible(False)
    panel(side, "What drives the spread")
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
