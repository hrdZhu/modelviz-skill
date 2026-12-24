"""分组相关性气泡矩阵

用气泡矩阵展示分组相关系数、显著性和相关方向。

数据列（data/data.csv，示例为模拟数据）：env:pH, env:SOC, env:TN, env:Salt, env:Clay, Proteo, Acido, Actino, Chloro, Firmi, Bactero, site
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(10)
    out = []
    for site, tilt in (("Forest", 0), ("Grassland", .5), ("Cropland", 1.1)):
        f = rng.normal(size=(60, 3))
        micro = f @ (rng.normal(0, .8, (3, 6)) + tilt * .3) + rng.normal(0, .8, (60, 6))
        env = f + rng.normal(0, .4, (60, 3))
        extra = f[:, :2] * -.8 + rng.normal(0, .7, (60, 2))
        out.append(pd.DataFrame(np.c_[env, extra, micro], columns=["env:pH", "env:SOC", "env:TN", "env:Salt", "env:Clay", "Proteo", "Acido", "Actino", "Chloro", "Firmi", "Bactero"]).assign(site=site))
    return pd.concat(out).round(4)


def draw(data):
    sites, env = data["site"].unique(), [c for c in data if c.startswith("env:")]
    taxa = [c for c in data if c not in env and c != "site"]
    fig, axes = canvas("Soil controls on microbial phyla shift with land use", "Bubble area = |r|, colour = direction; black outline = p < 0.01, pale = p ≥ 0.05", (9.2, 4.9), ncols=len(sites), sharey=True)
    for ax, (site, part) in zip(axes, data.groupby("site", sort=False)):
        for i, t in enumerate(taxa):
            for j, e in enumerate(env):
                r, p = stats.pearsonr(part[t], part[e])
                ax.scatter(j, i, s=620 * abs(r), color=DIV((r + 1) / 2), alpha=1 if p < .05 else .35, edgecolor=INK if p < .01 else "none", lw=1.2)
        ax.set(xticks=range(len(env)), xticklabels=[e[4:] for e in env], yticks=range(len(taxa)), yticklabels=taxa, xlim=(-.6, len(env) - .4), ylim=(len(taxa) - .4, -.6))
        ax.set_xticks(np.arange(len(env) - 1) + .5, minor=True)
        ax.set_yticks(np.arange(len(taxa) - 1) + .5, minor=True)
        ax.grid(which="minor")
        ax.tick_params(which="both", length=0, labelcolor=INK)
        ax.spines[:].set_visible(False)
        panel(ax, site)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), axes, "Pearson r")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=np.sqrt(620 * v), color="#B4BEC7", label=f"|r| = {v}") for v in (.2, .5, .8)], loc="outside lower center", ncols=3, columnspacing=3)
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
