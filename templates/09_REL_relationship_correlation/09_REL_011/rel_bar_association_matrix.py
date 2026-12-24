"""横向条形图与关联矩阵组合图

用横向条形图和关联矩阵组合展示单变量重要性与多变量关系。

数据列（data/data.csv，示例为模拟数据）：Age, BMI, Smoking, Glucose, LDL, Blood pressure, Exercise, Sleep, outcome
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(11)
    f = rng.normal(size=(140, 3))
    names = ["Age", "BMI", "Smoking", "Glucose", "LDL", "Blood pressure", "Exercise", "Sleep"]
    X = f @ rng.normal(0, .8, (3, 8)) + rng.normal(0, .8, (140, 8))
    y = X @ [.5, .35, .3, .45, .2, .4, -.3, -.1] + rng.normal(0, 1.2, 140)
    return pd.DataFrame(X, columns=names).assign(outcome=y).round(4)


def draw(data):
    X, y = data.drop(columns="outcome"), data["outcome"]
    effect = X.apply(lambda c: stats.pearsonr(c, y)[0])
    order = effect.abs().sort_values(ascending=False).index
    n, R = len(order), X[order].corr().to_numpy()
    fig, (mat, bar) = canvas(f"{order[0]} is most strongly tied to the outcome", "Left: association among predictors; right: each predictor against the outcome with 95% interval", (9, 4.9), ncols=2, sharey=True, width_ratios=[1.35, 1])
    for i in range(n):
        for j in range(i):
            shade = DIV((R[i, j] + 1) / 2)
            mat.scatter(j, i, marker="s", s=1050 * abs(R[i, j]) + 40, color=shade, lw=0)
            if abs(R[i, j]) > .45:
                mat.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", size=7.5, color=ink_on(shade))
        mat.text(i, i, order[i].replace(" ", "\n"), ha="center", va="center", weight="bold", size=8)
    mat.set(xlim=(-.6, n - .3), ylim=(n - .4, -.6), xticks=[], yticks=[])
    bare(mat)
    for i, name in enumerate(order):
        r = effect[name]
        z, half = np.arctanh(r), 1.96 / np.sqrt(len(X) - 3)
        bar.barh(i, r, height=.56, color=PALETTE[0] if r > 0 else PALETTE[3])
        bar.plot(np.tanh([z - half, z + half]), [i, i], color=INK, lw=1)
        edge = np.tanh(z + half) if r > 0 else np.tanh(z - half)
        bar.text(edge + (.03 if r > 0 else -.03), i, f"{r:.2f}{stars(stats.pearsonr(X[name], y)[1])}", va="center", ha="left" if r > 0 else "right")
    bar.axvline(0, color=INK, lw=.9)
    reach = effect.abs().max() + .35
    bar.set(xlim=(-reach if effect.min() < 0 else -.05, reach), xlabel="Correlation with outcome")
    bar.spines["left"].set_visible(False)
    bar.tick_params(axis="y", length=0)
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
