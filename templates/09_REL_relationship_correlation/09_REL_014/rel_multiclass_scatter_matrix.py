"""多类别散点图矩阵

用多类别散点图矩阵展示多变量两两关系、分布和组别差异。

数据列（data/data.csv，示例为模拟数据）：SiO2 %, CaO %, MgO %, Na2O %, rock
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    out = []
    for name, m, s in (("Basalt", [49, 9.8, 7.5, 2.8], [1.6, 1.2, 1, .4]), ("Andesite", [59, 6.2, 3.8, 3.7], [2, 1, .8, .4]), ("Rhyolite", [73, 1.6, .9, 4.4], [1.8, .6, .4, .5])):
        z = rng.normal(size=(50, 4))
        z[:, 1] = -.6 * z[:, 0] + .8 * z[:, 1]
        z[:, 2] = .6 * z[:, 1] + .8 * z[:, 2]
        out.append(pd.DataFrame((m + z * s).clip(.05), columns=["SiO2 %", "CaO %", "MgO %", "Na2O %"]).assign(rock=name))
    return pd.concat(out).round(3)


def draw(data):
    names, groups = [c for c in data if c != "rock"], data["rock"].unique()
    n = len(names)
    f = {c: stats.f_oneway(*(p[c] for _, p in data.groupby("rock")))[0] for c in names}
    fig, axes = canvas(f"{max(f, key=f.get)} separates the three rock types best", "Lower: scatter with 95% ellipses; diagonal: densities; upper: within-group correlation", (7.6, 7), nrows=n, ncols=n)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            for k, g in enumerate(groups):
                part = data[data["rock"] == g]
                x, y = part[names[j]], part[names[i]]
                if i > j:
                    ax.scatter(x, y, s=10, color=PALETTE[k], alpha=.7, lw=0)
                    cloud(ax, x, y, PALETTE[k], 2.45)
                elif i == j:
                    grid = np.linspace(data[names[j]].min(), data[names[j]].max(), 160)
                    d = stats.gaussian_kde(x)(grid)
                    ax.fill_between(grid, d / d.max(), color=PALETTE[k], alpha=.3, lw=0)
                    ax.plot(grid, d / d.max(), color=PALETTE[k], lw=1.4)
                else:
                    r, p = stats.pearsonr(x, y)
                    ax.barh(-k, r, height=.62, color=PALETTE[k], alpha=.9 if p < .05 else .3)
                    ax.text(-1.55, -k, f"{r:+.2f}{stars(p)}", va="center", size=8.2)
            if i < j:
                ax.set(ylim=(-len(groups) + .2, .8))
                ax.axvline(0, color=MUTED, lw=.8)
                ax.set_xlim(-1.6, 1.05)
                ax.set_axis_off()
            elif i == j:
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                ax.set_ylim(0, 1.3)
                ax.text(.03, .97, names[i], transform=ax.transAxes, va="top", weight="bold")
            if i >= j:
                pad = np.ptp(data[names[j]]) * .08
                ax.set_xlim(data[names[j]].min() - pad, data[names[j]].max() + pad)
            ax.tick_params(labelbottom=i == n - 1, labelleft=j == 0 and i > 0)
    fig.legend(handles=[Patch(color=PALETTE[k], label=g) for k, g in enumerate(groups)], loc="outside lower center", ncols=len(groups))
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
