"""均值变化小提琴图

用多面板小提琴图展示多组数据分布形态和均值变化。

数据列（data/data.csv，示例为模拟数据）：panel, week, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(3)
    rows = []
    for k, site in enumerate(["Site 1", "Site 2", "Site 3", "Site 4", "Site 5", "Site 6"]):
        for i, week in enumerate(range(0, 16, 2)):
            centre = 42 + 9 * np.sin(i / 1.6 + k * .9) + 1.6 * i * (-1) ** k
            rows += [[site, week, v] for v in centre + rng.normal(0, 4.2, 46) + rng.choice([0, 6], 46, p=[.75, .25])]
    return pd.DataFrame(rows, columns=["panel", "week", "value"]).round(2)


def draw(data):
    panels, weeks = data["panel"].unique(), np.sort(data["week"].unique())
    mean = data.groupby(["panel", "week"])["value"].mean()
    swing = mean.groupby("panel").agg(np.ptp)
    fig, axes = canvas(f"{swing.idxmax()} varies most over the season", "Violin colour = weekly mean, box = quartiles, line = mean; stars mark a change from the first week (Welch t test)", (10.4, 6.8), nrows=2, ncols=3, sharey=True)
    ember = LinearSegmentedColormap.from_list("ember", ["#2D2B6F", "#3B7FA8", "#69BFA6", "#F4D35E", "#EE7B4D", "#B0234F"])
    norm = Normalize(mean.min(), mean.max())
    for ax, name in zip(axes.flat, panels):
        part = [data.query("panel == @name and week == @w")["value"].to_numpy() for w in weeks]
        for k, value in enumerate(part):
            shade = ember(norm(value.mean()))
            for body in ax.violinplot([value], positions=[k], widths=.92, showextrema=False)["bodies"]:
                body.set(facecolor=shade, alpha=.92, edgecolor=INK, lw=.5)
            ax.boxplot([value], positions=[k], widths=.16, patch_artist=True, showfliers=False, boxprops={"facecolor": "white", "lw": .7}, medianprops={"color": INK}, whiskerprops={"lw": .7}, showcaps=False)
            if k:
                ax.text(k, value.max() + 1.6, stars(stats.ttest_ind(part[0], value, equal_var=False).pvalue), ha="center", size=8)
        ax.plot(range(len(weeks)), [v.mean() for v in part], color=INK, lw=1, marker="o", ms=3, mfc="white", mew=.9, zorder=5)
        ax.axhline(part[0].mean(), color=MUTED, lw=.8, ls=":")
        ax.set_xticks(range(len(weeks)), [f"W{w}" for w in weeks], size=8)
        ax.grid(axis="y")
        ax.spines[:].set_visible(True)
        ax.set_title(f"{name}   Δ = {part[-1].mean() - part[0].mean():+.1f}", size=9, weight="bold", pad=4)
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    scale_bar(fig, plt.cm.ScalarMappable(norm, ember), axes, "Weekly mean", shrink=.9)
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
