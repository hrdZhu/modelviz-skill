"""博弈最优反应图

展示双方最优反应曲线、纳什均衡与逐步调整路径。

数据列（data/data.csv，示例为模拟数据）：intercept, slope, cost_1, cost_2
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
    return pd.DataFrame({"intercept": [120.0], "slope": [1.0], "cost_1": [18.0], "cost_2": [30.0]})


def draw(data):
    a, b, c1, c2 = data.iloc[0].astype(float)
    r1 = lambda q2: np.maximum((a - c1 - b * q2) / (2 * b), 0)
    r2 = lambda q1: np.maximum((a - c2 - b * q1) / (2 * b), 0)
    e1, e2 = (a - 2 * c1 + c2) / (3 * b), (a - 2 * c2 + c1) / (3 * b)
    profit = lambda x, y: (a - b * (x + y) - c1) * x
    top = (a - min(c1, c2)) / b * .62
    fig, ax = canvas(f"Firms settle at ({e1:.0f}, {e2:.0f})", "Cournot duopoly: best-response lines, firm 1 iso-profit curves, and step-by-step adjustment", (6.4, 5.7))
    gx, gy = np.meshgrid(np.linspace(0, top, 200), np.linspace(0, top, 200))
    z = profit(gx, gy)
    ax.contour(gx, gy, z, levels=np.sort(profit(e1, e2) * np.array([.4, .7, 1, 1.4, 1.9])), colors="#C6D1DB", linewidths=1)
    q = np.linspace(0, top, 200)
    ax.plot(r1(q), q, color=PALETTE[0], lw=2.4, label="Firm 1 best response")
    ax.plot(q, r2(q), color=PALETTE[3], lw=2.4, label="Firm 2 best response")
    x, y, path = top * .12, top * .08, [(top * .12, top * .08)]
    for step in range(10):
        x, y = (r1(y), y) if step % 2 == 0 else (x, r2(x))
        path.append((float(x), float(y)))
    ax.plot(*zip(*path), color=INK, lw=1.1, ls="--", marker="o", ms=4, label="Adjustment path")
    ax.scatter(e1, e2, marker="*", s=300, color=PALETTE[1], edgecolor=INK, zorder=5, label="Nash equilibrium")
    ax.text(.98, .55, f"profit 1 = {b * e1 ** 2:,.0f}\nprofit 2 = {b * e2 ** 2:,.0f}\nprice = {a - b * (e1 + e2):.0f}", transform=ax.transAxes, ha="right")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Output of firm 1", ylabel="Output of firm 2", aspect="equal")
    ax.legend(loc="upper right")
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
