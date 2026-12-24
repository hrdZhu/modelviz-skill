"""双目标帕累托前沿图

展示双目标优化的非支配解集、理想点和折中解。

数据列（data/data.csv，示例为模拟数据）：cost, emission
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
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, 260)
    lift = rng.gamma(1.4, .13, 260)
    return pd.DataFrame({"cost": 120 + 260 * x + 120 * lift, "emission": 95 * (1 - np.sqrt(x)) + 18 + 70 * lift}).round(2)


def draw(data):
    F = data.to_numpy(float)  # both objectives are minimised
    beaten = np.array([((F <= f).all(1) & (F < f).any(1)).any() for f in F])
    front = F[~beaten][F[~beaten][:, 0].argsort()]
    unit = (front - front.min(0)) / np.ptp(front, 0)
    knee = np.hypot(*unit.T).argmin()
    ideal = front.min(0)
    fig, ax = canvas(f"The knee costs {front[knee, 0]:.0f} and emits {front[knee, 1]:.0f}", f"{len(front)} non-dominated designs out of {len(F)}; star = closest to the ideal point", (6.8, 5))
    ax.scatter(*F[beaten].T, s=20, color="#C5CFD8", lw=0, label="Dominated")
    edge = np.r_[[[front[0, 0], F[:, 1].max() * 1.05]], front, [[F[:, 0].max() * 1.03, front[-1, 1]]]]
    ax.step(*edge.T, where="post", color=PALETTE[0], lw=1.6)
    ax.scatter(*front.T, s=46, color=PALETTE[0], edgecolor="white", zorder=3, label="Pareto front")
    ax.plot(*np.array([ideal, front[knee]]).T, color=PALETTE[3], lw=1.2, ls=":")
    ax.scatter(*ideal, marker="D", s=50, facecolor="white", edgecolor=PALETTE[3], lw=1.6, zorder=3, label="Ideal point")
    ax.scatter(*front[knee], marker="*", s=300, color=PALETTE[1], edgecolor=INK, lw=.8, zorder=4, label="Compromise")
    ax.set(xlabel="Cost, thousand", ylabel="Emissions, t")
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
