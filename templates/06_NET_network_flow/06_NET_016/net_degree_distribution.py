"""度分布双对数图

用双对数互补累积分布检验网络是否具有无标度特征。

数据列（data/data.csv，示例为模拟数据）：network, degree
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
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
    free, plain = nx.barabasi_albert_graph(2500, 3, seed=16), nx.gnm_random_graph(2500, 7491, seed=16)
    rows = [["Observed", d] for _, d in free.degree] + [["Random graph", d] for _, d in plain.degree]
    return pd.DataFrame(rows, columns=["network", "degree"])


def draw(data):
    fig, ax = canvas("The observed network has hubs a random graph lacks", "Complementary cumulative degree distribution with a maximum-likelihood power law", (6.6, 4.8))
    for i, (name, part) in enumerate(data.groupby("network")):
        k = np.sort(part["degree"][part["degree"] > 0])
        tail = 1 - np.arange(len(k)) / len(k)
        first = np.r_[True, np.diff(k) > 0]
        ax.scatter(k[first], tail[first], s=30, color=[PALETTE[0], MUTED][i], edgecolor="white", lw=.5, label=f"{name}, mean degree {k.mean():.1f}", zorder=3)
        if i == 0:
            low = np.quantile(k, .5)
            big = k[k >= low]
            gamma = 1 + len(big) / np.log(big / (low - .5)).sum()
            x = np.geomspace(low, k.max(), 50)
            ax.plot(x, (k >= low).mean() * (x / low) ** (1 - gamma), color=PALETTE[3], lw=2)
            ax.text(x[24], (k >= low).mean() * (x[24] / low) ** (1 - gamma) * 1.7, f"P(k) ∝ k^−{gamma:.2f}", color=PALETTE[3], weight="bold")
    ax.set(xscale="log", yscale="log", xlabel="Degree k", ylabel="P(K ≥ k)")
    ax.grid(which="major")
    ax.legend(loc="lower left")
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
