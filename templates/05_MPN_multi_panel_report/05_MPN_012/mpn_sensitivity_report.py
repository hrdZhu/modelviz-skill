"""灵敏度分析综合报告图

组合展示龙卷风图、单因素曲线、双因素热图与输出分布。

数据列（data/data.csv，示例为模拟数据）：parameter, base, low, high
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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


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
    return pd.DataFrame({"parameter": ["price", "demand", "unit_cost", "fixed_cost", "discount"], "base": [18.0, 5200, 9.5, 21000, .08],
                         "low": [15.0, 4100, 8.2, 18000, .05], "high": [21.0, 6100, 11.4, 26000, .12]})


def model(price, demand, unit_cost, fixed_cost, discount):
    """Five-year net present value of a product line; replace with your own model."""
    yearly = demand * (price / 18) ** -1.2 * (price - unit_cost) - fixed_cost
    return sum(yearly / (1 + discount) ** t for t in range(1, 6)) / 1000


def draw(data):
    par = data.set_index("parameter")
    base = par["base"].to_dict()
    centre = model(**base)
    swing = pd.DataFrame({p: [model(**{**base, p: par.loc[p, e]}) - centre for e in ("low", "high")] for p in base}).T
    swing = swing.loc[swing.abs().max(axis=1).sort_values().index]
    a_name, b_name = swing.index[-1], swing.index[-2]
    fig, axes = canvas(f"Net present value hinges on {a_name.replace('_', ' ')}", f"Base case {centre:,.0f} thousand; ranges follow the low and high bounds", (8.8, 6), nrows=2, ncols=2)
    a, b, c, d = axes.flat
    for i, (name, row) in enumerate(swing.iterrows()):
        for v, color in zip(row, (PALETTE[3], PALETTE[0])):
            a.barh(i, v, height=.58, color=color, alpha=.85)
    a.axvline(0, color=INK, lw=1)
    a.set(yticks=range(len(swing)), yticklabels=swing.index, xlabel="Change in NPV")
    a.legend(handles=[Patch(color=PALETTE[3], label="Low bound"), Patch(color=PALETTE[0], label="High bound")], loc="lower right")
    panel(a, "a  Tornado")
    unit = np.linspace(0, 1, 30)
    for i, name in enumerate(swing.index[::-1]):
        value = par.loc[name, "low"] + unit * (par.loc[name, "high"] - par.loc[name, "low"])
        b.plot(unit, [model(**{**base, name: v}) for v in value], color=PALETTE[i], label=name)
    b.set(xlabel="Position in range (0 = low, 1 = high)", ylabel="NPV")
    b.legend(fontsize=7.5)
    panel(b, "b  One at a time")
    u, v = (np.linspace(par.loc[n, "low"], par.loc[n, "high"], 40) for n in (a_name, b_name))
    gu, gv = np.meshgrid(u, v)
    z = model(**{**base, a_name: gu, b_name: gv})
    mesh = c.contourf(gu, gv, z, 12, cmap=SEQ)
    c.contour(gu, gv, z, levels=[0], colors=[PALETTE[3]], linewidths=2)
    c.set(xlabel=a_name, ylabel=b_name)
    scale_bar(fig, mesh, c, "NPV", shrink=.9)
    panel(c, "c  Joint effect (red = break-even)")
    rng = np.random.default_rng(0)
    draws = model(**{p: rng.triangular(par.loc[p, "low"], par.loc[p, "base"], par.loc[p, "high"], 5000) for p in base})
    count, edges, bars = d.hist(draws, 40, color=PALETTE[0], alpha=.7)
    for bar, x in zip(bars, edges):
        bar.set_color(PALETTE[3] if x < 0 else PALETTE[0])
    d.set(xlabel="NPV", yticks=[])
    panel(d, f"d  Monte Carlo, P(loss) = {np.mean(draws < 0):.1%}")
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
