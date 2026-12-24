"""径向层级树图

用径向树展示指标体系、分类体系或传播路径的层级。

数据列（data/data.csv，示例为模拟数据）：parent, child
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
    tree = {"Resilience": ["Economy", "Society", "Ecology", "Infrastructure"], "Economy": ["Income", "Diversity", "Savings", "Trade"], "Society": ["Education", "Health", "Trust"],
            "Ecology": ["Wetland", "Forest", "Biodiversity", "Soil"], "Infrastructure": ["Drainage", "Power", "Roads", "Telecom", "Shelter"]}
    return pd.DataFrame([[p, c] for p, kids in tree.items() for c in kids], columns=["parent", "child"])


def draw(data):
    kids = data.groupby("parent", sort=False)["child"].apply(list).to_dict()
    root = next(p for p in kids if p not in set(data["child"]))
    angle, depth, branch, leaves = {}, {root: 0}, {root: -1}, []

    def walk(node):
        for i, child in enumerate(kids.get(node, [])):
            depth[child], branch[child] = depth[node] + 1, i if node == root else branch[node]
            walk(child)
        if node not in kids:
            leaves.append(node)

    walk(root)
    for i, leaf in enumerate(leaves):
        angle[leaf] = 2 * np.pi * i / len(leaves)
    for node in sorted(kids, key=lambda n: -depth[n]):
        angle[node] = np.mean([angle[c] for c in kids[node]])
    deepest = max(depth.values())
    fig, ax = canvas(f"{len(leaves)} indicators under {len(kids[root])} pillars", f"Indicator system for {root.lower()}", (6.6, 6.7))
    point = {n: np.array([np.cos(angle[n]), np.sin(angle[n])]) * depth[n] / deepest for n in depth}
    t = np.linspace(0, 1, 40)
    for p, c in zip(data["parent"], data["child"]):
        r = (depth[p] + (depth[c] - depth[p]) * t) / deepest
        s = t * t * (3 - 2 * t)
        a = angle[c] + ((angle[p] if p != root else angle[c]) - angle[c]) * (1 - s)
        ax.plot(r * np.cos(a), r * np.sin(a), color=PALETTE[branch[c] % 8], lw=3.4 / depth[c], alpha=.6)
    for n, (x, y) in point.items():
        if n in kids:
            ax.text(x, y, n, ha="center", va="center", weight="bold", size=10 if n == root else 9, color="white" if branch[n] != 1 else INK,
                    bbox={"boxstyle": "round,pad=.45", "fc": INK if n == root else PALETTE[branch[n] % 8], "ec": "white", "lw": 1.5}, zorder=4)
        else:
            ax.scatter(x, y, s=44, color=PALETTE[branch[n] % 8], edgecolor="white", zorder=3)
            turn = np.degrees(angle[n]) % 360
            flip = 90 < turn < 270
            ax.text(x * 1.06, y * 1.06, n, rotation=turn + 180 * flip, rotation_mode="anchor", ha="right" if flip else "left", va="center")
    ax.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal")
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
