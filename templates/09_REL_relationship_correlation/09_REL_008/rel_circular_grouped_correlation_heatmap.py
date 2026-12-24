"""环状相关性热图-带有分组标注

用环状分组相关性热图展示变量分组、相关强度和显著性。

数据列（data/data.csv，示例为模拟数据）：Target:NPP, Target:LAI, Target:Yield, Target:Biomass, Climate:Rain, Climate:Temp, Climate:VPD, Climate:Wind, Climate:Sun, Soil:pH, Soil:SOC, Soil:N, Soil:P, Soil:K, Soil:Clay, Terrain:Slope, Terrain:Aspect, Terrain:Height, Terrain:TWI, Human:Roads, H …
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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(8)
    groups = {"Climate": ["Rain", "Temp", "VPD", "Wind", "Sun"], "Soil": ["pH", "SOC", "N", "P", "K", "Clay"], "Terrain": ["Slope", "Aspect", "Height", "TWI"], "Human": ["Roads", "GDP", "Farm", "Graze", "Night light"]}
    f = rng.normal(size=(70, 5))
    frame = {t: f[:, k] + rng.normal(0, .3, 70) for k, t in enumerate(("Target:NPP", "Target:LAI", "Target:Yield", "Target:Biomass"))}
    for g, names in groups.items():
        for n in names:
            frame[f"{g}:{n}"] = f @ rng.normal(0, .7, 5) + rng.normal(0, .7, 70)
    return pd.DataFrame(frame).round(4)


def draw(data):
    targets = [c for c in data if c.startswith("Target:")]
    drivers = [c for c in data if c not in targets]
    group = [c.split(":")[0] for c in drivers]
    kinds, gap = list(dict.fromkeys(group)), .8
    slot = np.array([i + gap * kinds.index(g) for i, g in enumerate(group)])
    unit = (2 * np.pi - .45) / (slot.max() + 1 + gap)
    angle, inner = .32 + slot * unit, 2.4
    fig, ax = canvas("Soil, climate and human factors relate differently to each target", "Rings = target variables, sectors = drivers in groups; dot = p < 0.05, larger dot = p < 0.001", (7.4, 7), subplot_kw={"projection": "polar"})
    ax.set(theta_offset=np.pi / 2, theta_direction=-1, ylim=(0, inner + len(targets) + 2))
    for k, t in enumerate(targets):
        radius = inner + len(targets) - 1 - k
        for a, d in zip(angle, drivers):
            r, p = stats.pearsonr(data[t], data[d])
            ax.bar(a, .94, bottom=radius, width=unit * .95, color=DIV((r + 1) / 2), lw=0)
            if p < .05:
                ax.scatter(a, radius + .47, s=26 if p < .001 else 7, color=ink_on(DIV((r + 1) / 2)), lw=0, zorder=3)
        ax.text(.05, radius + .47, t.split(":")[1], ha="center", va="center", size=8.5)
    outer = inner + len(targets) + .1
    for a, d in zip(angle, drivers):
        deg = np.degrees(a)
        ax.text(a, outer + .15, d.split(":")[1], rotation=90 - deg if deg < 180 else 270 - deg, rotation_mode="anchor", ha="left" if deg < 180 else "right", va="center")
    for k, g in enumerate(kinds):
        own = angle[[x == g for x in group]]
        arc = np.linspace(own[0] - unit * .45, own[-1] + unit * .45, 40)
        ax.fill_between(arc, inner - .35, inner - .1, color=PALETTE[k], lw=0)
        ax.text(arc.mean(), inner - 1, g, ha="center", va="center", weight="bold", color=PALETTE[k], size=9)
    ax.set_axis_off()
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r", shrink=.4)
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
