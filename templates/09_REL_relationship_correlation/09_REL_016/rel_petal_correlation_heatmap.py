"""花瓣状相关性热图

用花瓣状环形热图展示多组变量相关矩阵和分组注释。

数据列（data/data.csv，示例为模拟数据）：Target:Water yield, Target:Soil retention, Target:Carbon storage, Target:Habitat quality, Climate:Rain, Climate:Heat, Climate:Sun, Climate:Wind, Soil:SOC, Soil:N, Soil:pH, Soil:Sand, Human:Roads, Human:Farm, Human:Income, Human:Light
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(16)
    names = ["Climate:Rain", "Climate:Heat", "Climate:Sun", "Climate:Wind", "Soil:SOC", "Soil:N", "Soil:pH", "Soil:Sand", "Human:Roads", "Human:Farm", "Human:Income", "Human:Light"]
    f = rng.normal(size=(75, 4))
    frame = {f"Target:{t}": f[:, k] + rng.normal(0, .35, 75) for k, t in enumerate(("Water yield", "Soil retention", "Carbon storage", "Habitat quality"))}
    return pd.DataFrame(frame | {n: f @ rng.normal(0, .65, 4) + rng.normal(0, .7, 75) for n in names}).round(4)


def draw(data):
    targets = [c for c in data if c.startswith("Target:")]
    drivers = [c for c in data if c not in targets]
    kinds = list(dict.fromkeys(c.split(":")[0] for c in drivers))
    step = 2 * np.pi / len(drivers)
    fig, axes = canvas("Each ecosystem service has its own pattern of drivers", "Petal length = |r|, fill = sign and strength, pale = not significant; outer arc = driver group", (8.2, 8.4), nrows=2, ncols=2, subplot_kw={"projection": "polar"})
    t = np.linspace(-1, 1, 60)
    for ax, target in zip(axes.flat, targets):
        ax.set(theta_offset=np.pi / 2, theta_direction=-1, ylim=(0, 1.32))
        ax.fill(np.linspace(0, 2 * np.pi, 100), np.ones(100), color="#F6F8FA", lw=0)
        ax.plot(np.linspace(0, 2 * np.pi, 100), np.full(100, .5), color=HAIR, lw=1)
        for k, d in enumerate(drivers):
            r, p = stats.pearsonr(data[target], data[d])
            s = np.linspace(0, 1, 60)
            wide = .46 * step * np.sin(np.pi * s ** .8) ** .8
            edge = np.r_[k * step - wide, k * step + wide[::-1]]
            ax.fill(edge, np.r_[s, s[::-1]] * abs(r), color=DIV((r + 1) / 2), alpha=1 if p < .05 else .4, lw=0, zorder=2)
            ax.plot([k * step] * 2, [0, abs(r)], color="white", lw=.7, zorder=3)
            ax.text(k * step, 1.21, d.split(":")[1], ha="center", va="center", size=8)
            arc = k * step + t * step * .46
            ax.fill_between(arc, 1.02, 1.07, color=PALETTE[4 + kinds.index(d.split(":")[0])], lw=0)
        ax.set_axis_off()
        ax.set_title(target.split(":")[1], weight="bold", size=10)
    fig.legend(handles=[Patch(color=PALETTE[4 + k], label=g) for k, g in enumerate(kinds)], loc="outside lower center", ncols=len(kinds))
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), axes, "Pearson r", shrink=.4)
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
