"""百分比堆叠、内嵌饼图与箱线图报告

用百分比堆叠、内嵌饼图和箱线图组合展示多层分类贡献与分布。

数据列（data/data.csv，示例为模拟数据）：sector, site, source, emission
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(10)
    rows = []
    for s in ["Steel", "Cement", "Power", "Chemical"]:
        for site in range(24):
            for k, v in zip(["Fuel", "Process", "Transport"], rng.dirichlet((5, 3, 1.5)) * rng.lognormal(3, .45)):
                rows.append([s, site, k, v])
    return pd.DataFrame(rows, columns=["sector", "site", "source", "emission"]).round(3)


def draw(data):
    table = data.pivot_table(index="sector", columns="source", values="emission", aggfunc="sum")
    share = table.div(table.sum(axis=1), axis=0) * 100
    total = data.groupby(["sector", "site"])["emission"].sum()
    fig, ax = canvas("Fuel dominates, but site totals vary widely",
                     "Source composition by sector, overall mix, and site-level distribution", (8.6, 4.8),
                     mosaic="sbb;pbb", width_ratios=[1.3, 1, 1], height_ratios=[1.2, 1])
    base = np.zeros(len(share))
    for k, name in enumerate(share):
        ax["s"].barh(share.index, share[name], left=base, color=PALETTE[k], edgecolor="white", lw=1.5, height=.65)
        base += share[name].to_numpy()
    ax["s"].set(xlabel="Share, %", xlim=(0, 100))
    panel(ax["s"], "a  Composition")
    mix = table.sum()
    ax["p"].pie(mix, colors=PALETTE[:len(mix)], startangle=90, counterclock=False, wedgeprops={"width": .42, "ec": "white", "lw": 2},
                labels=[f"{n}\n{v:.0%}" for n, v in zip(mix.index, mix / mix.sum())], textprops={"size": 8.5})
    panel(ax["p"], "b  Overall mix")
    rng = np.random.default_rng(0)
    for i, name in enumerate(share.index):
        value = total[name].to_numpy()
        ax["b"].boxplot(value, positions=[i], widths=.34, showfliers=False, patch_artist=True,
                        boxprops={"fc": "#DCE7F0", "ec": "none"}, medianprops={"color": INK, "lw": 2},
                        whiskerprops={"color": MUTED}, capprops={"visible": False})
        ax["b"].scatter(i + rng.uniform(-.11, .11, len(value)), value, s=14, color=PALETTE[0], alpha=.7, zorder=3, lw=0)
    ax["b"].set(xticks=range(len(share)), xticklabels=share.index, ylabel="Site emission, kt")
    ax["b"].grid(axis="y")
    panel(ax["b"], "c  Site totals")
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
