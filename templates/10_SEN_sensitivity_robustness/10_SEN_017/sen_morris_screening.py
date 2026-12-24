"""Morris 筛选散点图

用 Morris 基本效应均值与标准差区分线性、非线性和交互影响的参数。

数据列（data/data.csv，示例为模拟数据）：parameter, low, high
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
    names = ["Infection", "Recovery", "Contact", "Mobility", "Immunity", "Birth", "Death", "Season", "Delay"]
    return pd.DataFrame({"parameter": names, "low": [.2, .05, 1.5, 0, 0, .01, .005, 0, 1], "high": [.6, .2, 2.4, 1, .5, .03, .015, .4, 10]})


def model(X):  # replace: rows are samples, columns follow the parameter table
    a, g, c, m, i, b, d, s, w = X.T
    r0 = a * c * (1 + .5 * m) * (1 - i) / (g + d)
    return 100 * (1 - 1 / np.maximum(r0, 1.001)) * (1 + .3 * s * m) - 1.2 * w + 80 * b


def draw(data):
    k, routes, levels = len(data), 60, 8
    rng, low = np.random.default_rng(0), data["low"].to_numpy()
    span, step = data["high"].to_numpy() - low, levels / (2 * (levels - 1))
    effect = np.zeros((routes, k))
    for r in range(routes):
        x = rng.integers(0, levels // 2, k) / (levels - 1)
        up = rng.random(k) < .5
        x = np.where(up, x, x + step)
        path = [x.copy()]
        order = rng.permutation(k)
        for j in order:
            x[j] += step if up[j] else -step
            path.append(x.copy())
        change = np.diff(model(low + np.array(path) * span))
        effect[r, order] = change / np.where(up[order], step, -step)
    star, sd = np.abs(effect).mean(0), effect.std(0, ddof=1)
    top = max(star.max(), sd.max()) * 1.12
    fig, ax = canvas(f"{data['parameter'][star.argmax()]} matters most; {(star < .1 * star.max()).sum()} parameters can be fixed", f"{routes} trajectories, {routes * (k + 1)} model runs; area = μ*; lines mark σ/μ* = 0.1, 0.5 and 1", (6.8, 5.2))
    for slope, text in ((.1, "linear"), (.5, "monotonic"), (1, "non-linear or interacting")):
        end = min(top, top / slope)
        ax.plot([0, end], [0, slope * end], color="#BAC5CF", lw=1, ls="--")
        ax.text(end * .9, slope * end * .9, text, rotation=np.degrees(np.arctan(slope)), rotation_mode="anchor", transform_rotates_text=True, ha="right", va="bottom", size=8, color=MUTED)
    weak = star < .1 * star.max()
    ax.scatter(star, sd, s=50 + 380 * star / star.max(), color=np.where(weak, "#A9B4BE", PALETTE[0]), alpha=.85, edgecolor="white", lw=1.4, zorder=3)
    for x, y, t, w in zip(star, sd, data["parameter"], weak):
        if not w:
            ax.annotate(t, (x, y), (0, 13), textcoords="offset points", ha="center", weight="bold", zorder=4)
    ax.text(.02, .97, "Fixed at base: " + ", ".join(data["parameter"][weak]), transform=ax.transAxes, va="top", size=8.5, color=MUTED)
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Mean absolute elementary effect μ*", ylabel="Standard deviation σ")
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
