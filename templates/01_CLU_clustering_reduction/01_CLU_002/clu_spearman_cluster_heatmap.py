"""Spearman层次聚类相关性热图

用 Spearman 相关系数、显著性和层次聚类展示两组变量的关联模式。

数据列（data/data.csv，示例为模拟数据）：env_pH, env_SOC, env_TN, env_TP, env_TK, env_NH4, env_NO3, env_Moist, env_Temp, env_Rain, env_Clay, env_Sand, env_CEC, env_EC, env_Fe, env_Mn, env_Zn, env_Cu, sp_Proteobacteria, sp_Acidobacteria, sp_Actinobacteria, sp_Chloroflexi, sp_Bacteroidetes, s …
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy import stats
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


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
    rng = np.random.default_rng(2)
    driver = rng.normal(size=(64, 5))
    soil = ["pH", "SOC", "TN", "TP", "TK", "NH4", "NO3", "Moist", "Temp", "Rain", "Clay", "Sand", "CEC", "EC", "Fe", "Mn", "Zn", "Cu"]
    taxa = ["Proteobacteria", "Acidobacteria", "Actinobacteria", "Chloroflexi", "Bacteroidetes", "Firmicutes", "Gemmatimonas",
            "Nitrospirae", "Planctomycetes", "Verrucomicrobia", "Cyanobacteria", "Rokubacteria", "Latescibacteria", "Ascomycota",
            "Basidiomycota", "Mortierella", "Glomeromycota", "Chytridiomycota", "Rozellomycota", "Thaumarchaeota", "Euryarchaeota",
            "Crenarchaeota", "Cercozoa", "Ciliophora", "Nematoda", "Rotifera"]
    frame = {f"env_{n}": driver[:, i % 5] * (-1) ** (i // 5) + rng.normal(0, .8, 64) for i, n in enumerate(soil)}
    frame |= {f"sp_{n}": driver[:, i % 5] * (-1) ** (i // 7) + .5 * driver[:, (i + 2) % 5] + rng.normal(0, 1.1, 64) for i, n in enumerate(taxa)}
    return pd.DataFrame(frame).round(3)


def draw(data):
    env, species = ([c for c in data if c.startswith(k)] for k in ("env_", "sp_"))
    test = [[stats.spearmanr(data[a], data[b]) for b in env] for a in species]
    rho = np.array([[t.statistic for t in line] for line in test])
    p = np.array([[t.pvalue for t in line] for line in test])
    tide = LinearSegmentedColormap.from_list("tide", ["#0C5C63", "#4FA8A0", "#BFE0D6", "#FBF7EE", "#F6C6A2", "#E07A5F", "#8E2F4F"])
    fig, ax = canvas(f"{(p < .05).sum()} of {p.size} taxon–environment links are significant", "Spearman rank correlation with average-linkage order; * p<0.05  ** p<0.01  *** p<0.001",
                     (8.4, 7.6), mosaic=".t.;lhm", width_ratios=[1, 6.5, .8], height_ratios=[1, 7.5])
    trees = [hierarchy.linkage(m, "average") for m in (rho, rho.T)]
    group = [hierarchy.fcluster(t, 5, "maxclust") for t in trees]
    style = {"no_labels": True, "color_threshold": 0, "above_threshold_color": INK}
    with plt.rc_context({"lines.linewidth": .9}):
        rows = hierarchy.dendrogram(trees[0], ax=ax["l"], orientation="left", **style)["leaves"]
        cols = hierarchy.dendrogram(trees[1], ax=ax["t"], **style)["leaves"]
    ax["l"].invert_yaxis()
    top = np.abs(rho).max()
    grid = ax["h"]
    shown = grid.pcolormesh(rho[np.ix_(rows, cols)], cmap=tide, vmin=-top, vmax=top, edgecolor="white", lw=.7)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            grid.text(j + .5, i + .56, stars(p[r, c]), ha="center", va="center", size=7, color=ink_on(tide((rho[r, c] / top + 1) / 2)))
        grid.add_patch(Rectangle((-.45, i), .35, 1, color=PALETTE[group[0][r] - 1], lw=0, clip_on=False))
    for j, c in enumerate(cols):
        grid.add_patch(Rectangle((j, -.75), 1, .55, color=PALETTE[group[1][c] + 1], lw=0, clip_on=False))
    grid.set(xlim=(0, len(cols)), ylim=(len(rows), 0), yticks=[])
    grid.set_xticks(np.arange(len(cols)) + .5, [env[c][4:] for c in cols], rotation=90, size=8.5)
    bars = ax["m"]
    strength = np.abs(rho[rows]).mean(1)
    bars.barh(np.arange(len(rows)) + .5, strength, .75, color=[PALETTE[group[0][r] - 1] for r in rows], alpha=.85)
    bars.set(ylim=(len(rows), 0), xticks=[0, .3], xlabel="mean |ρ|")
    bars.set_yticks(np.arange(len(rows)) + .5, [species[r][3:] for r in rows], size=8)
    bars.yaxis.tick_right()
    for side in ("l", "t", "h", "m"):
        bare(ax[side])
    ax["l"].set_xticks([]), ax["t"].set_yticks([])
    scale_bar(fig, shown, list(ax.values()), "Spearman ρ", shrink=.45, aspect=18)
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
