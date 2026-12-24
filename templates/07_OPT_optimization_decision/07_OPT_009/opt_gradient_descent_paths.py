"""梯度下降路径比较图

在等高线上比较不同优化器从同一点出发的搜索路径。

数据列（data/data.csv，示例为模拟数据）：method, step, x, y
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def surface(x, y):
    return .08 * x ** 2 + 1.6 * y ** 2 + .35 * np.sin(2.5 * x)


def demo_data():
    grad = lambda p: np.array([.16 * p[0] + .875 * np.cos(2.5 * p[0]), 3.2 * p[1]])
    rows = []
    for name in ("Gradient descent", "Momentum", "Adam"):
        p, m, v = np.array([-6.2, 2.4]), np.zeros(2), np.zeros(2)
        for t in range(1, 61):
            rows.append([name, t - 1, *p])
            g = grad(p)
            if name == "Adam":
                m, v = .9 * m + .1 * g, .99 * v + .01 * g ** 2
                p = p - .45 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .99 ** t)) + 1e-8)
            else:
                m = (.86 if name == "Momentum" else 0) * m + g
                p = p - (.12 if name == "Momentum" else .3) * m
    return pd.DataFrame(rows, columns=["method", "step", "x", "y"]).round(4)


def draw(data):
    f = surface(data["x"], data["y"])
    final = f.groupby(data["method"]).last()
    fig, (left, right) = canvas(f"{final.idxmin()} reaches the lowest basin", "Search paths from a common start, and objective value per step", (9, 4.5), ncols=2, width_ratios=[1.6, 1])
    gx, gy = np.meshgrid(np.linspace(-7, 5, 240), np.linspace(-3, 3, 160))
    left.contourf(gx, gy, surface(gx, gy), 18, cmap=SEQ.reversed(), alpha=.6)
    left.contour(gx, gy, surface(gx, gy), 18, colors="white", linewidths=.5)
    for i, name in enumerate(data["method"].unique()):
        part, color = data[data["method"] == name], [PALETTE[1], PALETTE[3], INK][i % 3]
        left.plot(part["x"], part["y"], color=color, lw=1.8, marker="o", ms=3.2, label=name)
        left.scatter(part["x"].iloc[-1], part["y"].iloc[-1], s=110, marker="X", color=color, edgecolor="white", zorder=4)
        right.plot(part["step"], f[part.index], color=color, lw=2, label=f"{name}: {final[name]:.2f}")
    left.set(xlabel="θ₁", ylabel="θ₂", xlim=(-7, 5), ylim=(-3, 3))
    left.legend(loc="lower right", facecolor="white", frameon=True, framealpha=.85, edgecolor="none")
    right.set(xlabel="Step", ylabel="Objective")
    right.grid(axis="y")
    right.legend(title="Final value")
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
