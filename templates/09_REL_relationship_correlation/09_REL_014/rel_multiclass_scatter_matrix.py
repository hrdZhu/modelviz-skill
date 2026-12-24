"""多类别散点图矩阵

用多类别散点图矩阵展示多变量两两关系、分布和组别差异。

数据列（data/data.csv，示例为模拟数据）：SiO2 %, CaO %, MgO %, Na2O %, FeO %, rock
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def cloud(ax, x, y, color, scale=2.0):
    """Covariance ellipse at ``scale`` standard deviations."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    turn = np.linspace(0, 2 * np.pi, 100)
    ring = vectors @ (scale * np.sqrt(values)[:, None] * np.array([np.cos(turn), np.sin(turn)]))
    ax.fill(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, alpha=0.12, lw=0)
    ax.plot(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, lw=1.1)


def demo_data():
    rng = np.random.default_rng(14)
    centre = {"Basalt": [49, 10, 8, 2.4, 11], "Andesite": [59, 6.6, 3.6, 3.7, 6.5], "Rhyolite": [73, 1.4, .7, 4, 2]}
    spread = np.array([[4.5, -1.2, -1, .3, -.8], [-1.2, 1.1, .5, -.1, .4], [-1, .5, .8, -.1, .4], [.3, -.1, -.1, .2, -.05], [-.8, .4, .4, -.05, .8]])
    return pd.concat([pd.DataFrame(rng.multivariate_normal(m, spread * 1.6, 110), columns=["SiO2 %", "CaO %", "MgO %", "Na2O %", "FeO %"]).assign(rock=k) for k, m in centre.items()]).round(3)


def draw(data):
    names, groups = list(data.columns[:-1]), data["rock"].unique()
    n, tones = len(names), ["#7A2E8E", "#F08A24", "#1B9AAA", "#D1495B"]
    ratio = {c: stats.f_oneway(*(g[c] for _, g in data.groupby("rock"))).statistic for c in names}
    best = max(ratio, key=ratio.get)
    fig, axes = canvas(f"{best.split()[0]} separates the {len(groups)} rock types best (F = {ratio[best]:,.0f})", "Lower: samples with 95% ellipses; diagonal: densities; upper: r by class and pooled (cell colour); right: box plots", (9.6, 8), nrows=n, ncols=n + 1, gridspec_kw={"wspace": .02, "hspace": .02})
    fog = LinearSegmentedColormap.from_list("fog", ["#78B7D0", "#F8F6F1", "#F3A683"])
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            ax = axes[i, j]
            ax.tick_params(labelsize=7, labelbottom=i == n - 1, labelleft=j == 0)
            if i == j:
                grid = np.linspace(data[a].min(), data[a].max(), 160)
                for g, c in zip(groups, tones):
                    d = stats.gaussian_kde(data.loc[data["rock"] == g, a])(grid)
                    ax.fill_between(grid, d, color=c, alpha=.45, lw=0)
                    ax.plot(grid, d, color=c, lw=1.1)
                ax.set(yticks=[], ylim=(0, None))
            elif i > j:
                for g, c in zip(groups, tones):
                    part = data[data["rock"] == g]
                    ax.scatter(part[b], part[a], s=7, color=c, alpha=.6, lw=0)
                    cloud(ax, part[b], part[a], c, 2.45)
            else:
                pooled = data[a].corr(data[b])
                ax.set_facecolor(fog((pooled + 1) / 2))
                ax.text(.5, .86, f"r = {pooled:.2f}", ha="center", va="center", transform=ax.transAxes, size=9, weight="bold")
                for k, (g, c) in enumerate(zip(groups, tones)):
                    r, p = stats.pearsonr(*data.loc[data["rock"] == g, [a, b]].to_numpy().T)
                    ax.text(.5, .62 - .22 * k, f"{r:.2f}{stars(p)}", ha="center", va="center", transform=ax.transAxes, size=8.5, color=c, weight="bold")
                ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(True)
        axes[i, 0].set_ylabel(a, size=8.5)
        axes[-1, i].set_xlabel(a, size=8.5)
        box = axes[i, n].boxplot([data.loc[data["rock"] == g, a] for g in groups], widths=.62, patch_artist=True, flierprops={"ms": 2}, medianprops={"color": INK})
        for patch, c in zip(box["boxes"], tones):
            patch.set(facecolor=c, alpha=.7)
        axes[i, n].spines[:].set_visible(True)
        axes[i, n].set_yticklabels([])
        axes[i, n].set_xticks([])
    fig.legend(handles=[Patch(color=c, label=g) for g, c in zip(groups, tones)], loc="outside lower center", ncols=len(groups))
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
