"""蜂群分布图

用互不重叠的蜂群点展示每个样本及组内密度。

数据列（data/data.csv，示例为模拟数据）：lab, result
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


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def demo_data():
    rng = np.random.default_rng(8)
    rows = [[g, v] for g, s, m, n in (("Lab A", .5, 7, 70), ("Lab B", .9, 7.3, 75), ("Lab C", .35, 6.6, 60), ("Lab D", 1.3, 7, 70), ("Lab E", .6, 7.9, 65)) for v in rng.normal(m, s, n)]
    return pd.DataFrame(rows, columns=["lab", "result"]).round(2)


def draw(data):
    target, labs = data["result"].median(), data["lab"].unique()
    spread = data.groupby("lab")["result"].std()
    fig, ax = canvas(f"{spread.idxmax()} is the least repeatable", "Every measurement; thick bar = median, number = standard deviation; dashed = overall median", (7, 4.6))
    ax.axhline(target, color=MUTED, ls="--", lw=1)
    for i, lab in enumerate(labs):
        value = data.loc[data["lab"] == lab, "result"].to_numpy()
        color = PALETTE[3] if lab == spread.idxmax() else PALETTE[0]
        ax.scatter(i + swarm(value, 22, .34), value, s=24, color=color, alpha=.75, edgecolor="white", lw=.5)
        ax.plot([i - .3, i + .3], [np.median(value)] * 2, color=INK, lw=3)
        ax.text(i, data["result"].max() + .35, f"s = {spread[lab]:.2f}", ha="center", size=8.5, color=MUTED)
    ax.set(xticks=range(len(labs)), xticklabels=labs, ylabel="Measured pH")
    ax.tick_params(axis="x", length=0, labelcolor=INK)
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
