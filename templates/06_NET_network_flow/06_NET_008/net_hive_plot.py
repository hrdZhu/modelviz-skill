"""蜂巢网络图

把节点按角色分配到径向轴上，用弧线展示跨类型连接。

数据列（data/data.csv，示例为模拟数据）：source, source_type, target, target_type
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
    rng = np.random.default_rng(8)
    kind = {f"{k[0]}{i + 1}": k for k, n in (("Plant", 16), ("Insect", 20), ("Bird", 12)) for i in range(n)}
    names = list(kind)
    pull = rng.pareto(1.6, len(names)) + .3
    rows = set()
    while len(rows) < 110:
        a, b = rng.choice(len(names), 2, p=pull / pull.sum(), replace=False)
        if kind[names[a]] != kind[names[b]]:
            rows.add(tuple(sorted((names[a], names[b]))))
    return pd.DataFrame([[a, kind[a], b, kind[b]] for a, b in sorted(rows)], columns=["source", "source_type", "target", "target_type"])


def draw(data):
    kind = dict(zip(data["source"], data["source_type"])) | dict(zip(data["target"], data["target_type"]))
    degree = pd.concat([data["source"], data["target"]]).value_counts()
    axes = pd.unique(np.array(list(kind.values())))
    theta = {k: np.pi / 2 - 2 * np.pi * i / len(axes) for i, k in enumerate(axes)}
    radius = {}
    for k in axes:
        member = [n for n in degree.index[::-1] if kind[n] == k]
        radius |= {n: 1.2 + 4 * i / max(len(member) - 1, 1) for i, n in enumerate(member)}
    pairs = data.groupby(["source_type", "target_type"]).size()
    fig, ax = canvas("Highly connected species link across trophic levels", "Nodes sit on their type axis, ordered outwards by degree", (6.4, 6.2), subplot_kw={"projection": "polar"})
    for row in data.itertuples():
        a, b = theta[row.source_type], theta[row.target_type]
        b = a + (b - a + np.pi) % (2 * np.pi) - np.pi
        t = np.linspace(0, 1, 50)
        s = t * t * (3 - 2 * t)
        left = min((row.source_type, row.target_type), key=list(axes).index)
        ax.plot(a + (b - a) * t, radius[row.source] + (radius[row.target] - radius[row.source]) * s, color=PALETTE[list(axes).index(left)], alpha=.4, lw=1.1)
    for i, k in enumerate(axes):
        ax.plot([theta[k]] * 2, [1, 5.4], color=INK, lw=1.4)
        ax.text(theta[k], 6.1, k, ha="center", va="center", weight="bold")
    for n, r in radius.items():
        ax.scatter(theta[kind[n]], r, s=12 + 9 * degree[n], color=PALETTE[list(axes).index(kind[n])], edgecolor="white", lw=.7, zorder=3)
    ax.set_ylim(0, 6.3)
    ax.axis("off")
    ax.text(.5, -.02, " · ".join(f"{a}–{b}: {v}" for (a, b), v in pairs.items()), transform=ax.transAxes, ha="center", color=MUTED, size=8)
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
