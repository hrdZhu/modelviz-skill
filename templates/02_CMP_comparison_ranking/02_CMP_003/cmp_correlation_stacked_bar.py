"""相关性分析堆叠条形图

用堆叠条形图展示多个因子在不同分组中的相关贡献或构成差异。

数据列（data/data.csv，示例为模拟数据）：region, factor, r2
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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(3)
    factors = ["Elevation", "Slope", "Aspect", "Rain", "Heat", "Soil", "Vegetation", "Human"]
    rows = []
    for k, zone in enumerate(["Humid", "Semi-humid", "Semi-arid", "Arid"]):
        for i, season in enumerate(["Spring", "Summer", "Autumn", "Winter"]):
            part = rng.dirichlet(np.array([3, 2, 1.2, 3 + k, 2 + i, 2, 3 - .5 * k, 1.5]) * 1.6) * (.88 - .09 * k + .08 * np.sin(i * 1.7))
            rows += [[f"{zone}|{season}", f, v] for f, v in zip(factors, part)]
    return pd.DataFrame(rows, columns=["region", "factor", "r2"]).round(4)


def draw(data):
    table = data.pivot(index="region", columns="factor", values="r2")[data["factor"].unique()].loc[data["region"].unique()]
    zones = [r.split("|")[0] for r in table.index]
    total, names = table.sum(axis=1), list(dict.fromkeys(zones))
    lead = table.sum().idxmax()
    tones = ["#6A1B4D", "#B3325F", "#E2685A", "#F5A65B", "#F7DC8C", "#9BD0B0", "#3E9FA3", "#23577E"]
    fig, ax = canvas(f"{lead} explains the largest share across zones", "Stacked relative importance (R²) by season; numbers on top = total; ring = mean composition of the zone", (9, 6.6))
    at = np.arange(len(table)) + .7 * np.array([names.index(z) for z in zones])
    base = np.zeros(len(table))
    for c, shade in zip(table, tones):
        ax.bar(at, table[c], .86, bottom=base, color=shade, edgecolor="white", lw=.8, label=c)
        for x, b, v in zip(at, base, table[c]):
            if v > .055:
                ax.text(x, b + v / 2, f"{v:.2f}"[1:], ha="center", va="center", size=7, color=ink_on(matplotlib.colors.to_rgb(shade)))
        base += table[c].to_numpy()
    for x, v in zip(at, total):
        ax.text(x, v + .012, f"{v:.2f}", ha="center", size=8, weight="bold")
    top = total.max() * 1.62
    for name in names:
        here = at[[z == name for z in zones]]
        ax.axvspan(here[0] - .6, here[-1] + .6, color="#F3F5F7", zorder=0, lw=0)
        ax.text(here.mean(), -.17 * top, name, ha="center", weight="bold")
        ax.plot([here[0] - .45, here[-1] + .45], [-.135 * top] * 2, color=INK, lw=1, clip_on=False)
        ring = ax.inset_axes([here.mean() - 1.75, total.max() * 1.1, 3.5, top * .33], transform=ax.transData)
        ring.pie(table[[z == name for z in zones]].mean(), colors=tones, startangle=90, wedgeprops={"width": .42, "edgecolor": "white", "lw": .7})
        ring.text(0, 0, f"{total[[z == name for z in zones]].mean():.2f}", ha="center", va="center", size=8.5, weight="bold")
    ax.set_xticks(at, [r.split("|")[1] for r in table.index], rotation=45, ha="right", rotation_mode="anchor", size=8.5)
    ax.set(ylabel="Explained variance, R²", ylim=(0, top), xlim=(at[0] - .7, at[-1] + .7), yticks=np.arange(0, total.max() + .1, .2))
    ax.spines[:].set_visible(True)
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(.5, 1), columnspacing=1.2)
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
