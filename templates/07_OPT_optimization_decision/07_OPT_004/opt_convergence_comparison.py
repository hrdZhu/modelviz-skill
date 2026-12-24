"""多算法收敛曲线图

比较多种算法多次运行的中位收敛曲线与四分位带。

数据列（data/data.csv，示例为模拟数据）：algorithm, run, iteration, gap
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
    rng = np.random.default_rng(4)
    rows = []
    for name, rate, floor, spread in (("GA", .022, .12, .5), ("PSO", .05, .06, .6), ("DE", .035, .008, .35), ("Hybrid", .075, .002, .3)):
        for run in range(15):
            speed, bottom = rate * rng.lognormal(0, .25), floor * rng.lognormal(0, spread)
            y = np.minimum.accumulate(80 * np.exp(-speed * np.arange(0, 201, 4)) * rng.lognormal(0, .12, 51) + bottom)
            rows += [[name, run, t, v] for t, v in zip(range(0, 201, 4), y)]
    return pd.DataFrame(rows, columns=["algorithm", "run", "iteration", "gap"]).round(6)


def draw(data):
    q = data.groupby(["algorithm", "iteration"])["gap"].quantile([.25, .5, .75]).unstack()
    final = q[.5].groupby("algorithm").last().sort_values()
    fig, ax = canvas(f"{final.index[0]} converges fastest and deepest", f"Median optimality gap over {data['run'].nunique()} runs with interquartile bands, log scale", (7.2, 4.7))
    ends = np.log10(final.to_numpy())
    for i in range(1, len(ends)):
        ends[i] = max(ends[i], ends[i - 1] + .28)
    for i, name in enumerate(data["algorithm"].unique()):
        part = q.loc[name]
        ax.fill_between(part.index, part[.25], part[.75], color=PALETTE[i], alpha=.17, lw=0)
        ax.plot(part.index, part[.5], color=PALETTE[i], lw=2.6 if name == final.index[0] else 1.7)
        ax.text(part.index[-1] * 1.02, 10 ** ends[final.index.get_loc(name)], f"{name}  {final[name]:.3g}", va="center", weight="bold", size=8.8)
    ax.set(yscale="log", xlabel="Iteration", ylabel="Gap to the known optimum", xlim=(0, data["iteration"].max() * 1.2))
    ax.grid(axis="y")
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
