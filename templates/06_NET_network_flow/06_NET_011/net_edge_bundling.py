"""层级边捆绑图

沿层级树捆绑连线，减少环形网络中的线条杂乱。

数据列（data/data.csv，示例为模拟数据）：source_group, source, target_group, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.cluster import hierarchy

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
    rng = np.random.default_rng(11)
    area = np.repeat(["Frontal", "Parietal", "Temporal", "Occipital", "Limbic"], (11, 9, 10, 8, 8))
    names = [f"{a[:2]}{i + 1}" for a in pd.unique(area) for i in range((area == a).sum())]
    rows = []
    for _ in range(130):
        a, b = rng.choice(len(names), 2, replace=False)
        if area[a] == area[b] or rng.random() < .55 or {area[a], area[b]} == {"Frontal", "Limbic"}:
            rows.append([area[a], names[a], area[b], names[b]])
    return pd.DataFrame(rows, columns=["source_group", "source", "target_group", "target"])


def draw(data):
    pairs = pd.concat([data[["source_group", "source"]].set_axis(["g", "n"], axis=1), data[["target_group", "target"]].set_axis(["g", "n"], axis=1)])
    nodes = pairs.drop_duplicates().sort_values(["g", "n"]).reset_index(drop=True)
    code = pd.factorize(nodes["g"])[0]
    slot = np.arange(len(nodes)) + 2 * code
    angle = np.pi / 2 - 2 * np.pi * slot / (len(nodes) + 2 * (code.max() + 1))
    where = dict(zip(nodes["n"], range(len(nodes))))
    centre = {g: angle[nodes["g"] == g].mean() for g in nodes["g"].unique()}
    fig, ax = canvas("Within-lobe links dominate, but lobes stay connected", f"{len(data)} links bundled along the region hierarchy; colour = source region", (6.6, 6.7))
    t = np.linspace(0, 1, 60)[:, None]
    for row in data.itertuples():
        i, j = where[row.source], where[row.target]
        pole = lambda a, r: np.array([r * np.cos(a), r * np.sin(a)])
        points = [pole(angle[i], 1), pole(centre[row.source_group], .55), pole(centre[row.target_group], .55), pole(angle[j], 1)]
        if row.source_group == row.target_group:
            points = [points[0], pole(centre[row.source_group], .68), pole(centre[row.source_group], .68), points[3]]
        path = (1 - t) ** 3 * points[0] + 3 * t * (1 - t) ** 2 * points[1] + 3 * t ** 2 * (1 - t) * points[2] + t ** 3 * points[3]
        ax.plot(*path.T, color=PALETTE[code[i]], alpha=.38, lw=1.1)
    degree = pairs["n"].value_counts()
    for i, row in nodes.iterrows():
        x, y = np.cos(angle[i]), np.sin(angle[i])
        ax.scatter(x, y, s=10 + 7 * degree[row["n"]], color=PALETTE[code[i]], zorder=3, lw=0)
        turn = np.degrees(angle[i]) % 360
        flip = 90 < turn < 270
        ax.text(x * 1.05, y * 1.05, row["n"], rotation=turn + 180 * flip, rotation_mode="anchor", ha="right" if flip else "left", va="center", size=7.5)
    for c, (g, a) in enumerate(centre.items()):
        ax.text(1.32 * np.cos(a), 1.32 * np.sin(a), g, ha="center", va="center", weight="bold", color=PALETTE[c])
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.42, 1.42), aspect="equal")
    ax.axis("off")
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
