"""遗传算法种群演化图

展示各代种群适应度分布、最优值与多样性变化。

数据列（data/data.csv，示例为模拟数据）：generation, fitness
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


def demo_data():
    rng = np.random.default_rng(5)
    x, rows = rng.uniform(-5, 5, (50, 4)), []

    def fitness(z):
        return -(z ** 2 - 6 * np.cos(2 * np.pi * z) + 6).sum(1)

    for g in range(41):
        f = fitness(x)
        rows += [[g, v] for v in f]
        pick = rng.integers(0, 50, (50, 2, 3))
        parent = np.take_along_axis(pick, f[pick].argmax(2)[..., None], 2)[..., 0]
        mask = rng.random((50, 4)) < .5
        child = np.where(mask, x[parent[:, 0]], x[parent[:, 1]]) + (rng.random((50, 4)) < .25) * rng.normal(0, .5, (50, 4))
        child[0] = x[f.argmax()]
        x = child
    return pd.DataFrame(rows, columns=["generation", "fitness"]).round(4)


def draw(data):
    group = data.groupby("generation")["fitness"]
    best, mean, sd = group.max(), group.mean(), group.std()
    fig, (top, low) = canvas(f"Fitness improves from {best.iloc[0]:.1f} to {best.iloc[-1]:.2f}", "Every individual per generation, with best, mean and population diversity", (7.2, 5.3), nrows=2, sharex=True, height_ratios=[3, 1])
    rng = np.random.default_rng(0)
    top.scatter(data["generation"] + rng.uniform(-.3, .3, len(data)), data["fitness"], c=data["generation"], cmap=SEQ, vmin=-15, s=8, alpha=.6, lw=0)
    top.plot(best, color=PALETTE[3], lw=2.4, label="Best")
    top.plot(mean, color=INK, lw=1.8, ls="--", label="Mean")
    top.set(ylabel="Fitness", ylim=(data["fitness"].quantile(.01), max(1, best.max() + 2)))
    top.legend(loc="lower right", ncols=2)
    low.fill_between(sd.index, sd, color=PALETTE[2], alpha=.35, lw=0)
    low.plot(sd, color=PALETTE[2])
    low.set(xlabel="Generation", ylabel="Diversity (s.d.)", ylim=(0, None), xlim=(-.6, data["generation"].max() + .6))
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
