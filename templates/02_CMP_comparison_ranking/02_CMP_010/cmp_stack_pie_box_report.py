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
from matplotlib.patches import Patch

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


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def demo_data():
    rng = np.random.default_rng(10)
    sources = ["Power", "Industry", "Transport", "Building", "Farming"]
    regions = ["Northvale", "Eastport", "Midland", "Westhill", "Lakeside", "Southbay", "Highmoor", "Riverton", "Oakfield", "Stonegate"]
    size = np.sort(rng.gamma(2.2, 50, 10))[::-1] + 25
    mix = rng.dirichlet([5, 4, 3, 2.5, 1.5], 10)
    return pd.DataFrame([[r, y, s, size[i] * (1 + .16 * t * rng.uniform(.3, 1.4)) * mix[i, j] * (1 + (.12 - .06 * j) * t) * rng.uniform(.85, 1.15)]
                         for i, r in enumerate(regions) for t, y in enumerate((2000, 2005, 2010, 2015, 2020, 2025)) for j, s in enumerate(sources)], columns=["sector", "site", "source", "emission"]).round(2)


def draw(data):
    years, sources = sorted(data["site"].unique()), list(data["source"].unique())
    cube = {y: data[data["site"] == y].pivot(index="sector", columns="source", values="emission")[sources] for y in years}
    tones = ["#14324A", "#1F6F78", "#58B09C", "#F2C14E", "#E4572E"]
    total = pd.Series({y: t.to_numpy().sum() for y, t in cube.items()})
    layout = [[*map(str, years[:3] if i < 5 else years[3:]), f"b{i // 2}"] for i in range(10)]
    fig, ax = canvas(f"Emissions grew {total.iloc[-1] / total.iloc[0] - 1:.0%}, led by {(cube[years[-1]].sum() - cube[years[0]].sum()).idxmax().lower()}", "Bars: regions ranked within each year; pies: overall mix; right: distribution of regional shares by source", (12, 7.4), mosaic=layout, width_ratios=[1, 1, 1, .95])
    top = max(t.sum(axis=1).max() for t in cube.values())
    for y in years:
        here, part = ax[str(y)], cube[y].loc[cube[y].sum(axis=1).sort_values().index]
        left = np.zeros(len(part))
        for s, c in zip(sources, tones):
            here.barh(range(len(part)), part[s], .8, left=left, color=c, edgecolor="white", lw=.4)
            left += part[s].to_numpy()
        for i, v in enumerate(left):
            here.text(v + top * .012, i, f"{v:.0f}", va="center", size=7)
        here.set_yticks(range(len(part)), part.index, size=7.5)
        here.set(xlim=(0, top * 1.12), ylim=(-.6, len(part) - .4))
        here.tick_params(axis="y", length=0), here.tick_params(axis="x", labelsize=7)
        here.set_title(f"{y}   total {total[y]:,.0f} Mt", size=9, weight="bold", pad=3)
        here.spines[:].set_visible(True)
        pie = here.inset_axes([.56, .03, .43, .5])
        pie.pie(part.sum(), colors=tones, startangle=90, autopct=lambda q: f"{q:.0f}", pctdistance=.72, textprops={"size": 6.5, "color": "white"}, wedgeprops={"edgecolor": "white", "lw": .6})
    for k, (s, c) in enumerate(zip(sources, tones)):
        here = ax[f"b{k}"]
        share = [cube[y][s] / cube[y].sum(axis=1) * 100 for y in years]
        box = here.boxplot(share, widths=.55, patch_artist=True, showfliers=False, medianprops={"color": INK})
        for patch in box["boxes"]:
            patch.set(facecolor=c, alpha=.45, edgecolor=c)
        for i, v in enumerate(share):
            here.scatter(i + 1 + swarm(v, 8, .2), v, s=8, color=c, edgecolor="white", lw=.3, zorder=3)
        here.plot(range(1, len(years) + 1), [v.mean() for v in share], color=INK, lw=.9)
        here.set_xticks(range(1, len(years) + 1), years if k == len(sources) - 1 else [], size=7.5)
        here.tick_params(axis="y", labelsize=7)
        here.set_ylabel(f"{s}, %", size=8)
        here.spines[:].set_visible(True)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(tones, sources)], loc="outside lower center", ncols=len(sources))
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
