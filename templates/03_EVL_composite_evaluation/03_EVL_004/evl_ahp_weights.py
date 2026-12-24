"""AHP 层次分析权重图

展示层次分析法判断矩阵、指标权重和一致性检验结果。

数据列（data/data.csv，示例为模拟数据）：Economy, Ecology, Society, Technology, Policy, criterion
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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    names = ["Economy", "Ecology", "Society", "Technology", "Policy"]
    upper = {(0, 1): 2, (0, 2): 3, (0, 3): 5, (0, 4): 4, (1, 2): 2, (1, 3): 4, (1, 4): 3, (2, 3): 3, (2, 4): 2, (3, 4): .5}
    M = np.eye(5)
    for (i, j), v in upper.items():
        M[i, j], M[j, i] = v, 1 / v
    return pd.DataFrame(M, columns=names).round(6).assign(criterion=names)


def draw(data):
    names = data["criterion"].tolist()
    M = data[names].to_numpy(float)
    n = len(M)
    value, vector = np.linalg.eig(M)
    k = value.real.argmax()
    weight = np.abs(vector[:, k].real) / np.abs(vector[:, k].real).sum()
    random_index = {3: .58, 4: .90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}[n]
    ratio = (value[k].real - n) / (n - 1) / random_index
    fig, (left, right) = canvas(f"{names[weight.argmax()]} carries {weight.max():.0%} of the weight",
                                f"Pairwise judgements; λmax = {value[k].real:.3f}, CR = {ratio:.3f} ({'consistent' if ratio < .1 else 'revise'}, limit 0.10)",
                                (8.2, 4.5), ncols=2, width_ratios=[1.15, 1])
    left.imshow(np.log(M), cmap=DIV, vmin=-np.log(9), vmax=np.log(9))
    for (i, j), v in np.ndenumerate(M):
        left.text(j, i, f"{v:.0f}" if v >= 1 else f"1/{1 / v:.0f}", ha="center", va="center", color=ink_on(DIV(np.log(v) / np.log(9) / 2 + .5)))
    left.set(xticks=range(n), yticks=range(n), xticklabels=names, yticklabels=names)
    left.set_xticks(np.arange(n - 1) + .5, minor=True)
    left.set_yticks(np.arange(n - 1) + .5, minor=True)
    left.grid(which="minor", color="white", lw=2.5)
    left.tick_params(which="both", length=0)
    left.tick_params(axis="x", labelsize=8)
    left.spines[:].set_visible(False)
    panel(left, "Judgement matrix")
    order = weight.argsort()
    right.hlines(range(n), 0, weight[order], color=PALETTE[0], lw=3)
    right.scatter(weight[order], range(n), s=1700 * weight[order] + 60, color=PALETTE[0], zorder=3)
    for y, v in enumerate(weight[order]):
        right.text(v + .055, y, f"{v:.1%}", va="center", weight="bold")
    right.set(yticks=range(n), yticklabels=[names[i] for i in order], xlim=(0, weight.max() * 1.35), ylim=(-.6, n - .3), xlabel="Weight")
    panel(right, "Eigenvector weights")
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
